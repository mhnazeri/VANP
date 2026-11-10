import argparse
import glob
import math
import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from omegaconf import OmegaConf

# Add project root to sys.path so VANP imports resolve
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from VANP.model.builder import build_models
from VANP.model.pretext_model import resnet_feature_map


class VANPInference:
    """Wrapper class for querying VANP policy and pretext attention models.

    Args:
        checkpoint_path: Path to the clean or raw .pth checkpoint.
        device: Target execution device ('cuda', 'cpu', or None for auto-detect).
    """

    def __init__(self, checkpoint_path: Union[str, Path], device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")

        self.ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)

        # 1. Resolve configuration
        if isinstance(self.ckpt, dict) and "config" in self.ckpt:
            self.cfg = OmegaConf.create(self.ckpt["config"])
        else:
            default_cfg = ROOT_DIR / "VANP" / "conf" / "config_pretext.yaml"
            if default_cfg.exists():
                self.cfg = OmegaConf.load(default_cfg)
            else:
                raise RuntimeError("No configuration found in checkpoint or default path.")

        self.obs_len = int(self.cfg.model.obs_len)      # Default: 6 frames (1.5s at 4Hz)
        self.pred_len = int(self.cfg.model.pred_len)    # Default: 20 waypoints (5.0s at 4Hz)
        self.action_size = int(self.cfg.model.action_size)
        self.goal_max_dist = float(getattr(self.cfg.dataset, "goal_max_dist", 10.0))

        # 2. Build models
        self.model, self.pretext_model = build_models(self.cfg, self.device, log=lambda *a: None)

        # 3. Load weights
        if isinstance(self.ckpt, dict) and "e2e_model" in self.ckpt:
            self.model.load_state_dict(self.ckpt["e2e_model"])
            if "pretext_model" in self.ckpt and self.pretext_model is not None:
                self.pretext_model.load_state_dict(self.ckpt["pretext_model"])
        elif isinstance(self.ckpt, dict):
            # Pure policy state dict
            self.model.load_state_dict(self.ckpt)
            self.pretext_model = None
        else:
            raise ValueError(f"Unrecognized checkpoint format: {type(self.ckpt)}")

        self.model.eval()
        if self.pretext_model is not None:
            self.pretext_model.eval()

        # 4. Action statistics for pretext CAM
        if isinstance(self.ckpt, dict) and "action_stats" in self.ckpt:
            self.action_mean = torch.as_tensor(self.ckpt["action_stats"]["mean"], device=self.device)
            self.action_std = torch.as_tensor(self.ckpt["action_stats"]["std"], device=self.device)
        else:
            self.action_mean = torch.tensor([4.986, 0.453], device=self.device)
            self.action_std = torch.tensor([4.680, 2.510], device=self.device)

        # Standard ImageNet image transform
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def format_goal(self, goal: Union[Sequence[float], np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Encodes local goal coordinates (x, y) into [cos(yaw), sin(yaw), distance / goal_max_dist].

        During training, the 3rd feature is normalized by goal_max_dist (default: 10.0m).
        Far goals (> goal_max_dist) are clamped to maintain heading while preserving the network's input domain.

        Args:
            goal: (x, y) tuple/array in robot frame (x forward in meters, y left in meters).

        Returns:
            torch.Tensor: (1, 3) tensor containing [cos(yaw), sin(yaw), normalized_distance].
        """
        if isinstance(goal, torch.Tensor) and goal.shape[-1] == 3:
            return goal.to(self.device, dtype=torch.float32)

        if isinstance(goal, torch.Tensor):
            gx, gy = float(goal[0]), float(goal[1])
        else:
            gx, gy = float(goal[0]), float(goal[1])

        dist = math.hypot(gx, gy)
        # Far waypoints: clamp along heading ray (matching training range and deployment)
        if dist > self.goal_max_dist and dist > 1e-6:
            scale = self.goal_max_dist / dist
            gx, gy = gx * scale, gy * scale
            dist = self.goal_max_dist

        yaw = math.atan2(gy, gx)
        norm_dist = dist / self.goal_max_dist
        return torch.tensor([[math.cos(yaw), math.sin(yaw), norm_dist]], device=self.device, dtype=torch.float32)

    def preprocess_images(self, images: Sequence[Union[str, Path, Image.Image, np.ndarray]]) -> torch.Tensor:
        """Preprocesses a sequence of images into model input tensor.

        Args:
            images: List of file paths, PIL Images, or NumPy arrays (length should match obs_len).

        Returns:
            torch.Tensor: (obs_len, 1, 3, 224, 224) observation tensor.
        """
        if len(images) == 0:
            raise ValueError("Empty image sequence passed to preprocess_images.")

        # Pad or trim to obs_len
        if len(images) < self.obs_len:
            images = [images[0]] * (self.obs_len - len(images)) + list(images)
        elif len(images) > self.obs_len:
            images = list(images)[-self.obs_len:]

        tensors = []
        for img in images:
            if isinstance(img, (str, Path)):
                img = Image.open(img).convert("RGB")
            elif isinstance(img, np.ndarray):
                img = Image.fromarray(img).convert("RGB")
            elif isinstance(img, Image.Image):
                img = img.convert("RGB")
            else:
                raise TypeError(f"Unsupported image type: {type(img)}")

            tensors.append(self.transform(img))

        # (obs_len, 1, 3, 224, 224)
        return torch.stack(tensors).unsqueeze(1).to(self.device)

    def predict_trajectory(
        self,
        past_frames: Union[torch.Tensor, Sequence],
        goal: Union[torch.Tensor, Sequence[float], np.ndarray],
    ) -> Tuple[np.ndarray, Optional[float]]:
        """Queries the policy to predict future trajectory waypoints.

        Args:
            past_frames: (obs_len, 1, 3, 224, 224) tensor of preprocessed frames,
                         or list of images (will be preprocessed automatically).
            goal: Either a (1, 3) normalized goal tensor or an (x, y) position in meters.

        Returns:
            waypoints: (pred_len, 2) array of predicted future (x, y) positions in meters.
            temp_dist: Estimated arrival score or temporal distance.
        """
        if not isinstance(past_frames, torch.Tensor):
            past_frames = self.preprocess_images(past_frames)

        goal_tensor = self.format_goal(goal)

        with torch.no_grad():
            actions, temp_dist = self.model(past_frames, goal_tensor)

        waypoints = actions[0].cpu().numpy()
        td = float(temp_dist[0].item()) if temp_dist is not None else None
        return waypoints, td

    def compute_attention_map(
        self,
        past_frames: torch.Tensor,
        predicted_waypoints: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Computes Grad-CAM visual attention heatmap on the latest observation frame.

        Args:
            past_frames: (obs_len, 1, 3, 224, 224) tensor of preprocessed frames.
            predicted_waypoints: (pred_len, 2) array of predicted positions.

        Returns:
            cam: (224, 224) normalized attention heatmap in [0, 1], or None if pretext model unavailable.
        """
        if self.pretext_model is None:
            return None

        batch_frames = past_frames.squeeze(1)
        pred_tensor = torch.as_tensor(predicted_waypoints, device=self.device, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            fmaps = resnet_feature_map(self.pretext_model.img_backbone, batch_frames)
            embeddings = self.pretext_model.image_compressor(
                torch.flatten(self.pretext_model.img_backbone.avgpool(fmaps), 1)
            )
            norm_actions = (pred_tensor[..., :2] - self.action_mean) / self.action_std
            action_z = self.pretext_model.action_projector(self.pretext_model.encode_actions(norm_actions))

        current_fmap = fmaps[-1:].clone().requires_grad_(True)
        with torch.enable_grad():
            past_embeds = embeddings[:-1].unsqueeze(0)
            cur_embed = self.pretext_model.image_compressor(
                torch.flatten(self.pretext_model.img_backbone.avgpool(current_fmap), 1)
            ).unsqueeze(1)
            imgs_ctx = torch.cat([past_embeds, cur_embed], dim=1)
            img_z = self.pretext_model.ctx_projector(self.pretext_model.contextualize(imgs_ctx))
            score = -F.mse_loss(img_z, action_z, reduction="none").mean(dim=-1).sum()
            (grads,) = torch.autograd.grad(score, current_fmap)

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * current_fmap.detach()).sum(dim=1))
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        cam = F.interpolate(cam.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False)
        return cam[0, 0].cpu().numpy()


def render_prediction_plot(
    latest_image: Union[Image.Image, np.ndarray],
    waypoints: np.ndarray,
    goal_xy: Tuple[float, float],
    cam_map: Optional[np.ndarray] = None,
    save_path: Optional[str] = "vanp_prediction.png",
):
    """Renders a publication-quality side-by-side plot of the camera view and BEV trajectory."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import cv2
    except ImportError as e:
        print(f"[VANP] Warning: Plotting requires matplotlib and opencv-python: {e}")
        return

    if isinstance(latest_image, Image.Image):
        img_np = np.asarray(latest_image)
    else:
        img_np = latest_image

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)

    # 1. Left Panel: Camera View & Attention Heatmap
    axes[0].imshow(img_np)
    if cam_map is not None:
        cam_resized = cv2.resize(cam_map, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_LINEAR)
        axes[0].imshow(cam_resized, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[0].set_title("Current Camera Observation with VANP Attention Overlay", fontsize=11, fontweight="bold")
    else:
        axes[0].set_title("Current Camera Observation (RGB)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # 2. Right Panel: Bird's-Eye View (BEV) Trajectory
    ax_bev = axes[1]
    xs = waypoints[:, 0]
    ys = waypoints[:, 1]
    gx, gy = goal_xy

    # Robot origin
    ax_bev.plot(0, 0, marker="o", color="#1f77b4", markersize=10, label="Robot Origin (0,0)")
    ax_bev.arrow(0, 0, 0, 0.8, head_width=0.3, head_length=0.3, fc="#1f77b4", ec="#1f77b4")

    # Predicted Waypoints
    ax_bev.plot(-ys, xs, "-o", color="#d62728", linewidth=2.5, markersize=5, label="VANP Predicted Trajectory (20 steps)")

    # Goal
    ax_bev.plot(-gy, gx, marker="*", color="#ff7f0e", markeredgecolor="black", markersize=16, label=f"Local Goal ({gx:.1f}m, {gy:.1f}m)")

    # Annotate final waypoint
    ax_bev.annotate(
        f"End: ({xs[-1]:.2f}m, {ys[-1]:.2f}m)",
        xy=(-ys[-1], xs[-1]),
        xytext=(-ys[-1] + 0.3, xs[-1] + 0.3),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.6),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
    )

    ax_bev.set_xlabel("Lateral Clearance (Meters, Left ← → Right)", fontsize=10)
    ax_bev.set_ylabel("Forward Distance (Meters)", fontsize=10)
    ax_bev.set_title("Ego-Frame Bird's-Eye View (BEV) Planning", fontsize=11, fontweight="bold")
    ax_bev.grid(True, linestyle="--", alpha=0.6)
    ax_bev.legend(loc="upper left", frameon=True, fontsize=9)

    max_range = max(max(xs.max(), gx) + 1.5, 4.0)
    max_lat = max(max(abs(ys).max(), abs(gy)) + 1.5, 2.5)
    ax_bev.set_xlim(-max_lat, max_lat)
    ax_bev.set_ylim(-0.5, max_range)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"[VANP] Prediction plot saved to: {save_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="VANP (Visual-Action Navigation Policy) - Load and Query Publication Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        default="VANP/checkpoint/vanp_e60_clean.pth",
        help="Path to the cleaned VANP checkpoint (default: VANP/checkpoint/vanp_e60_clean.pth)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device: 'cpu', 'cuda', or auto-detect (default: auto)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a synthetic quick-test query without needing real dataset images",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Directory containing image frames (will sort alphabetically and use the latest 6)",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="List of 6 image file paths for the observation window",
    )
    parser.add_argument(
        "--goal",
        nargs=2,
        type=float,
        default=[5.0, 0.0],
        metavar=("X", "Y"),
        help="Target goal in ego coordinates (meters forward, meters left). Default: 5.0 0.0",
    )
    parser.add_argument(
        "--cam",
        action="store_true",
        help="Compute and render Grad-CAM attention heatmap on the latest camera view",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save visualization plot of camera + attention and predicted BEV path",
    )
    parser.add_argument(
        "--out",
        default="vanp_prediction.png",
        help="Output filepath for the rendered visualization plot (default: vanp_prediction.png)",
    )

    args = parser.parse_args()

    # 1. Initialize Inference Engine
    vanp = VANPInference(args.checkpoint, device=args.device)

    total_params = sum(p.numel() for p in vanp.model.parameters())
    print(f"[VANP] Loaded {vanp.checkpoint_path.name} on {vanp.device} ({total_params:,} parameters).")
    print(f"[VANP] Observation window: {vanp.obs_len} frames | Prediction horizon: {vanp.pred_len} waypoints")
    print(f"[VANP] Goal normalization constant (goal_max_dist): {vanp.goal_max_dist} m")

    # 2. Prepare Input Frames
    goal_xy = (args.goal[0], args.goal[1])

    if args.images:
        image_files = args.images
        latest_img = Image.open(image_files[-1]).convert("RGB")
        frames_tensor = vanp.preprocess_images(image_files)
    elif args.image_dir:
        files = sorted(glob.glob(os.path.join(args.image_dir, "*.jpg")) + glob.glob(os.path.join(args.image_dir, "*.png")))
        if not files:
            raise FileNotFoundError(f"No .jpg or .png images found in directory: {args.image_dir}")
        selected_files = files[-vanp.obs_len:] if len(files) >= vanp.obs_len else files
        print(f"[VANP] Using {len(selected_files)} frames from {args.image_dir}")
        image_files = selected_files
        latest_img = Image.open(image_files[-1]).convert("RGB")
        frames_tensor = vanp.preprocess_images(selected_files)
    else:
        print("[VANP] No image files specified. Running in synthetic DEMO mode...")
        synthetic_frames = []
        for i in range(vanp.obs_len):
            arr = np.zeros((224, 224, 3), dtype=np.uint8)
            arr[:112, :] = [135, 206, 235]  # Sky
            arr[112:, :] = [100, 100, 100]  # Ground
            for y in range(112, 224):
                offset = int((y - 112) * 0.8)
                arr[y, max(0, 112 - offset) : min(224, 112 - offset + 4)] = [255, 255, 255]
                arr[y, max(0, 112 + offset) : min(224, 112 + offset + 4)] = [255, 255, 255]
            synthetic_frames.append(Image.fromarray(arr))
        latest_img = synthetic_frames[-1]
        frames_tensor = vanp.preprocess_images(synthetic_frames)

    # 3. Predict Trajectory
    print(f"\n[VANP] Querying policy with Goal: X = {goal_xy[0]:.2f} m, Y = {goal_xy[1]:.2f} m")
    waypoints, temp_dist = vanp.predict_trajectory(frames_tensor, goal_xy)

    # 4. Display Prediction Table
    print("\n" + "=" * 56)
    print("      VANP Epoch 60 - Predicted Trajectory Waypoints     ")
    print("=" * 56)
    print(f" {'Step':<5} | {'Time (s)':<9} | {'X Forward (m)':<15} | {'Y Lateral (m)':<15} ")
    print("-" * 56)
    dt = 1.0 / 4.0  # 4 Hz
    for i, (wx, wy) in enumerate(waypoints):
        step_time = (i + 1) * dt
        print(f" {i+1:<5} | {step_time:<9.2f} | {wx:<15.3f} | {wy:<15.3f} ")
    print("=" * 56)
    print(f"Endpoint Reach: Forward = {waypoints[-1, 0]:.2f} m, Lateral = {waypoints[-1, 1]:.2f} m")
    if temp_dist is not None:
        print(f"Estimated Temporal Distance Score: {temp_dist:.3f}")

    # 5. Compute Attention Map (if requested)
    cam_map = None
    if args.cam:
        if vanp.pretext_model is not None:
            print("\n[VANP] Computing Grad-CAM visual attention saliency map...")
            cam_map = vanp.compute_attention_map(frames_tensor, waypoints)
        else:
            print("\n[VANP] Warning: Pretext model not present in this checkpoint. Skipping CAM.")

    # 6. Render & Save Visualization Plot (if requested or in demo mode)
    if args.plot or args.cam or args.demo:
        render_prediction_plot(
            latest_image=latest_img,
            waypoints=waypoints,
            goal_xy=goal_xy,
            cam_map=cam_map,
            save_path=args.out,
        )

    print("\n[VANP] Query completed successfully.")


if __name__ == "__main__":
    main()
