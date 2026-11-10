"""Builds the pretext model and the downstream (end-to-end) policy from the config.

Shared by the training script and the inference tools so both construct exactly the same modules.
"""

import copy

import torch
from torchvision import models

from VANP.model.autoencoder import Autoencoder, Transformer
from VANP.model.model import EndToEnd
from VANP.model.policynet import TransformerPolicy, PoolingPolicy, MLPPolicy
from VANP.model.pretext_model import PretextModel
from VANP.utils.nn import init_weights, make_mlp


def build_models(cfg, device, log=print):
    """Returns (end_to_end_model, pretext_model) on `device`.

    Note: like before, this edits `cfg` in place (MLP dims, `cfg.finetune`, and removes the downstream encoder,
    goal encoder and controller sub-configs), so pass a copy if the config is used again.
    """
    model_cfg = cfg.model
    # action data encoder
    if model_cfg.action_encoder_type == "mlp":
        model_cfg.action_backbone.dims.insert(0, model_cfg.pred_len * model_cfg.action_size)
        action_encoder = make_mlp(**model_cfg.action_backbone)
        # reverse the dimensions for the decoder
        model_cfg.action_backbone.dims = list(reversed(model_cfg.action_backbone.dims))
        action_decoder = make_mlp(**model_cfg.action_backbone)
        # defining the model
        model = Autoencoder(action_encoder, action_decoder)
        if model_cfg.action_backbone_weights:
            weights = torch.load(model_cfg.action_backbone_weights, map_location=device)["model"]
            model.load_state_dict(weights)
        action_encoder = model.encoder

    elif model_cfg.action_encoder_type == "attn":
        action_encoder = Transformer(
            n_layers=model_cfg.attn.num_layers,
            d_model=model_cfg.attn.context_size,
            n_head=model_cfg.attn.nhead,
            n_action=model_cfg.action_size,
            d_hidden=model_cfg.attn.d_hid,
            pred_len=model_cfg.pred_len,
            action_type=model_cfg.action_type,
            dropout=model_cfg.attn.dropout,
            n_registers=model_cfg.attn.n_registers,
        ).to(device)

        if model_cfg.action_backbone_weights:
            weights = torch.load(model_cfg.action_backbone_weights, map_location=device)["model"]
            action_encoder.load_state_dict(weights)

    if "resnet" not in model_cfg.img_backbone.name.lower():
        raise ValueError(f"Only ResNet image backbones are supported, given {model_cfg.img_backbone.name}!")
    weights = "DEFAULT" if model_cfg.img_backbone.pretrained else None
    log(f"Using {model_cfg.img_backbone.name.upper()} as image backbone with weights {weights}!")
    # torchvision's default init (with zero_init_residual) is used when training from scratch
    image_encoder = models.get_model(
        model_cfg.img_backbone.name.lower(), weights=weights, zero_init_residual=True
    ).to(device, memory_format=torch.channels_last)
    image_encoder.fc = torch.nn.Identity()

    image_encoder.device = device
    pretext_model = PretextModel(
        image_encoder,
        action_encoder,
        action_encoder_type=model_cfg.action_encoder_type,
        feature_size=model_cfg.feature_size,
        projection_dim=model_cfg.projection_dim,
        hidden_dim=model_cfg.hidden_dim,
        n_registers=model_cfg.n_registers,
        nhead=model_cfg.nhead,
        num_layers=model_cfg.num_layers,
        obs_len=model_cfg.obs_len,
        dropout=model_cfg.dropout,
    )
    # freeze the weights
    if model_cfg.freeze_action_backbone:
        log("FREEZING action encoder!")
        pretext_model.freeze_action_backbone = True

    downstream = cfg.model_downstream
    # local goal encoder: (cos, sin, distance) of the goal
    downstream.goal_encoder.dims.insert(0, 3)
    downstream.goal_encoder.dims.append(downstream.obs_context_size)
    goal_encoder = make_mlp(**downstream.goal_encoder).to(device)
    goal_encoder.apply(init_weights(**cfg.init_model))
    downstream.controller.dims.insert(0, downstream.obs_context_size)
    downstream.controller.dims.append(downstream.action_size * downstream.pred_len)
    controller = make_mlp(**downstream.controller).to(device)
    controller.apply(init_weights(**cfg.init_model))

    if downstream.policy.lower() == "attn":
        # initialize the transformer policy
        controller = TransformerPolicy(
            controller,
            d_model=downstream.obs_context_size,
            nhead=downstream.nhead,
            d_hid=downstream.d_hid,
            num_layers=downstream.num_layers,
            dropout=downstream.dropout,
            obs_len=downstream.obs_len,
            n_registers=downstream.n_registers,
        )
    elif downstream.policy == "avg":
        controller = PoolingPolicy(controller, downstream.obs_context_size)
    elif downstream.policy == "mlp":
        controller = MLPPolicy(controller, downstream.obs_context_size, downstream.obs_len)

    # removing these config keys since they're no longer needed
    cfg.finetune = downstream.image_encoder.freeze_weights
    del downstream.image_encoder
    del downstream.goal_encoder
    del downstream.controller
    # the probe has its own copy of the encoder, synced from the pretext model by Learner.update_weights()
    model = EndToEnd(copy.deepcopy(image_encoder), goal_encoder, controller, **downstream)
    model.image_compressor = copy.deepcopy(pretext_model.image_compressor)
    # freeze before wrapping the model for DDP; requires_grad must not change afterwards
    if cfg.finetune:
        model.image_encoder.requires_grad_(False)
        model.image_compressor.requires_grad_(False)
        if isinstance(model.controller, TransformerPolicy):
            model.controller.ctx_token_emb.requires_grad_(False)

    return model.to(device), pretext_model.to(device)
