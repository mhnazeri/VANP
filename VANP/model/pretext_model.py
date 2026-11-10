import torch
from torch import nn
import torch.nn.functional as F
import copy

from VANP.utils.nn import get_output_size
from VANP.model.autoencoder import PositionalEncoding


class Projector(nn.Module):
    """Projector for Barlow Twins"""

    def __init__(self, in_dim, hidden_dim=2048, out_dim=128):
        super().__init__()

        self.layer1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim, eps=1e-5, affine=True),
            nn.ReLU(inplace=True),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim, eps=1e-5, affine=True),
            nn.ReLU(inplace=True),
        )
        self.layer3 = nn.Sequential(
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


def resnet_feature_map(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Returns the last convolutional feature map (before global pooling) of a torchvision ResNet"""
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    return net.layer4(net.layer3(net.layer2(net.layer1(x))))


class PretextModel(nn.Module):
    def __init__(
        self,
        img_backbone,
        action_backbone,
        *,
        action_encoder_type: str = "mlp",
        feature_size: int = 512,
        projection_dim: int = 8192,
        hidden_dim: int = 8192,
        n_registers: int = 4,
        nhead: int = 4,
        num_layers: int = 4,
        obs_len: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.action_encoder_type = action_encoder_type
        self.projection_dim = projection_dim
        self.obs_len = obs_len
        self.img_backbone = img_backbone
        self.action_backbone = action_backbone
        # when True the action encoder is used as a fixed target (no gradients, eval mode)
        self.freeze_action_backbone = False
        img_encoder_output_size = get_output_size(
            copy.deepcopy(self.img_backbone), "conv", img_backbone.device
        )
        if action_encoder_type == "mlp":
            action_encoder_output_size = self.action_backbone[-1].out_features
        elif action_encoder_type == "attn":
            action_encoder_output_size = self.action_backbone.d_model
        if img_encoder_output_size != feature_size:
            self.image_compressor = nn.Sequential(
                nn.Linear(img_encoder_output_size, feature_size), nn.LeakyReLU()
            )
        else:
            self.image_compressor = nn.Identity()
        if action_encoder_output_size != feature_size:
            self.action_compressor = nn.Sequential(
                nn.Linear(action_encoder_output_size, feature_size), nn.LeakyReLU()
            )
        else:
            self.action_compressor = nn.Identity()

        # one projector per branch; the three inputs come from different distributions
        self.ctx_projector = Projector(feature_size, hidden_dim, projection_dim)
        self.future_projector = Projector(feature_size, hidden_dim, projection_dim)
        self.action_projector = Projector(feature_size, hidden_dim, projection_dim)
        # Transformer module
        transformer_encoder_layer = nn.TransformerEncoderLayer(
            feature_size, nhead, hidden_dim, dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            transformer_encoder_layer, num_layers, enable_nested_tensor=False
        )
        self.positional_encoding = PositionalEncoding(feature_size, obs_len + 1 + n_registers)
        # pre-norm transformers need a final norm; same layout as TransformerPolicy.ln so the weights transfer
        self.ln = nn.LayerNorm(feature_size)

        # cls token to save the context
        self.ctx_token_emb = nn.Parameter(torch.zeros(1, 1, feature_size))
        nn.init.trunc_normal_(self.ctx_token_emb, std=0.02)
        # register tokens
        self.n_registers = n_registers
        if n_registers > 0:
            self.reg_token_emb = nn.Parameter(torch.zeros(1, n_registers, feature_size))
            nn.init.trunc_normal_(self.reg_token_emb, std=0.02)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_action_backbone:
            self.action_backbone.eval()
        return self

    def encode_images(self, x: torch.Tensor) -> torch.Tensor:
        return self.image_compressor(self.img_backbone(x))

    def contextualize(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, T, L) frame embeddings -> (B, L) context token"""
        B = frames.size(0)
        tokens = [self.ctx_token_emb.expand(B, -1, -1), frames]
        if self.n_registers > 0:
            tokens.append(self.reg_token_emb.expand(B, -1, -1))
        # concat the ctx token to the beginning of the sequence
        x = self.positional_encoding(torch.cat(tokens, dim=1))
        return self.ln(self.transformer_encoder(x)[:, 0, :])

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_action_backbone):
            if self.action_encoder_type == "mlp":
                action_embed = self.action_backbone(actions.flatten(start_dim=1))
            elif self.action_encoder_type == "attn":
                action_embed, _ = self.action_backbone(actions)
        return self.action_compressor(action_embed)

    def forward(self, frames, future_frame, actions):
        T = len(frames)
        # a single backbone call for the history and the future frame
        feats = self.encode_images(torch.cat([*frames, future_frame], dim=0))
        feats = feats.view(T + 1, -1, feats.size(-1))  # (T+1, B, L)
        past, future = feats[:T].transpose(0, 1), feats[T]  # (B, T, L), (B, L)

        ctx = self.contextualize(past)
        action_embed = self.encode_actions(actions)
        return {
            "img_embed": past[:, -1],  # current frame embedding, pre-projector
            "ctx": ctx,  # context embedding, pre-projector
            "img_z": self.ctx_projector(ctx),
            "future_frame_z": self.future_projector(future),
            "action_z": self.action_projector(action_embed),
        }

    @torch.enable_grad()
    def gradcam(self, frames, actions) -> torch.Tensor:
        """Grad-CAM on the last ResNet stage of the current frame, w.r.t. the agreement between the visual context and
        the future actions. Highlights the image regions that make the vision embedding predictive of the trajectory.

        Run in eval mode. The gradient is only taken w.r.t. the feature map, so no parameter receives a gradient.
        Returns (B, h, w) maps in [0, 1].
        """
        with torch.no_grad():
            past = torch.stack([self.encode_images(f) for f in frames[:-1]], dim=1)
            action_z = self.action_projector(self.encode_actions(actions))
            fmap = resnet_feature_map(self.img_backbone, frames[-1])
        fmap.requires_grad_(True)
        current = self.image_compressor(torch.flatten(self.img_backbone.avgpool(fmap), 1))
        img_z = self.ctx_projector(self.contextualize(torch.cat([past, current.unsqueeze(1)], dim=1)))
        score = -F.mse_loss(img_z, action_z, reduction="none").mean(dim=-1)
        (grads,) = torch.autograd.grad(score.sum(), fmap)
        cam = F.relu((grads.mean(dim=(2, 3), keepdim=True) * fmap).sum(dim=1))
        return (cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)).detach()


if __name__ == "__main__":
    pass
