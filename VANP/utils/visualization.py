"""Figures and metrics to follow the pretext training across epochs.

All the figures are built from fixed validation samples, so the same image/trajectory can be compared between epochs:
* sample grid      : current frame, Grad-CAM, and the bird's-eye view (BEV) of the future trajectory per sample
* sample history   : the Grad-CAM of one sample at several epochs side by side, plus the probe predictions per epoch
* spectrum         : normalized singular values of the embeddings per epoch (a collapsing embedding loses its tail)
* PCA              : 2D projection of the context embeddings colored by the future lateral offset (left vs right)
* curves           : per-epoch metrics (losses, effective rank, kNN trajectory R2, Grad-CAM statistics)
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator


def upsample(cams: torch.Tensor, size) -> np.ndarray:
    """(N, h, w) maps in [0, 1] -> (N, H, W) numpy maps at the image resolution"""
    return F.interpolate(cams[:, None].float(), size=tuple(size), mode="bilinear").squeeze(1).cpu().numpy()


@torch.no_grad()
def cam_stats(cams: torch.Tensor, previous: torch.Tensor = None) -> dict:
    """Summary statistics of (N, h, w) Grad-CAM maps

    cam_top_fraction: share of the activation mass in the top third of the image (mostly sky/building tops)
    cam_entropy     : normalized entropy of the map; 1 is uniform (unfocused), lower is more focused
    cam_change      : mean absolute change w.r.t. the previous visualized epoch (-> 0 when the attention settles)
    """
    cams = cams.float()
    mass = cams / (cams.sum(dim=(1, 2), keepdim=True) + 1e-8)
    h = cams.size(1)
    p = mass.flatten(1) + 1e-12
    stats = {
        "cam_top_fraction": mass[:, : max(1, h // 3)].sum(dim=(1, 2)).mean().item(),
        "cam_entropy": (-(p * p.log()).sum(1) / np.log(p.size(1))).mean().item(),
    }
    if previous is not None and previous.shape == cams.shape:
        stats["cam_change"] = (cams - previous.float()).abs().mean().item()
    return stats


@torch.no_grad()
def embedding_spectrum(z: torch.Tensor) -> np.ndarray:
    """Singular values of the centered embeddings, normalized to sum to 1"""
    z = z.float() - z.float().mean(dim=0)
    # centering N samples leaves at most N - 1 non-zero singular values
    s = torch.linalg.svdvals(z)[: z.size(0) - 1]
    return (s / (s.sum() + 1e-8)).cpu().numpy()


@torch.no_grad()
def knn_trajectory_r2(z: torch.Tensor, trajectories: torch.Tensor, k: int = 10) -> float:
    """Leave-one-out kNN regression of the future trajectory from the embedding (cosine similarity).

    R2 of predicting each sample's trajectory as the mean trajectory of its k nearest neighbors in embedding space.
    It grows when samples that look alike to the encoder also move alike, which is the goal of the pretext task.
    """
    z = F.normalize(z.float(), dim=-1)
    y = trajectories.flatten(1).float()
    sim = z @ z.T
    sim.fill_diagonal_(-float("inf"))
    idx = sim.topk(min(k, z.size(0) - 1), dim=1).indices
    pred = y[idx].mean(dim=1)
    ss_res = (y - pred).pow(2).sum()
    ss_tot = (y - y.mean(dim=0)).pow(2).sum()
    return (1 - ss_res / (ss_tot + 1e-8)).item()


def _bev(ax, gt: np.ndarray, preds=None, title: str = None):
    """Bird's-eye view in the robot frame: forward is up, left is left (like the camera image).

    gt: (T, 2) ego-frame positions (x forward, y left). preds: list of (label, (T, 2), color)
    """
    ax.plot(0, 0, marker="^", color="black", markersize=8)
    ax.plot(-gt[:, 1], gt[:, 0], "-o", color="tab:green", markersize=2, linewidth=2, label="ground truth")
    for label, pred, color in preds or []:
        ax.plot(-pred[:, 1], pred[:, 0], "-", color=color, linewidth=1.2, label=label)
    span = max(2.0, float(np.abs(gt).max()) * 1.2)
    ax.set_xlim(-span / 2, span / 2)
    ax.set_ylim(-0.5, span)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=6)
    if title:
        ax.set_title(title, fontsize=8)


def samples_figure(images: np.ndarray, cams: np.ndarray, gt: np.ndarray, preds: np.ndarray = None, epoch: int = 0):
    """One row per sample: frame | Grad-CAM overlay | BEV with ground truth (and the latest probe prediction)"""
    n = len(images)
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.6 * n), squeeze=False)
    for i in range(n):
        axes[i, 0].imshow(images[i])
        axes[i, 1].imshow(images[i])
        axes[i, 1].imshow(cams[i], alpha=0.5, cmap="jet", vmin=0, vmax=1)
        for ax in axes[i, :2]:
            ax.axis("off")
        axes[i, 0].set_title(f"sample {i}", fontsize=8)
        axes[i, 1].set_title("Grad-CAM (vision-action agreement)", fontsize=8)
        pred = [("probe prediction", preds[i], "tab:red")] if preds is not None else None
        _bev(axes[i, 2], gt[i], pred, title="future trajectory (BEV)")
    axes[0, 2].legend(fontsize=6, loc="upper right")
    fig.suptitle(f"Epoch {epoch}", fontsize=10)
    fig.tight_layout()
    return fig


def history_figure(image: np.ndarray, cams: list, gt: np.ndarray, preds: list, sample: int, max_cols: int = 8):
    """Grad-CAM of the same sample at several epochs, plus the probe predictions of every validated epoch.

    cams: list of (epoch, (H, W) map). preds: list of (epoch, (T, 2) prediction)
    """
    if len(cams) > max_cols:
        # evenly spaced epochs, always keeping the first and the latest
        keep = np.unique(np.linspace(0, len(cams) - 1, max_cols).round().astype(int))
        cams = [cams[i] for i in keep]
    cols = len(cams) + 1
    fig, axes = plt.subplots(1, cols, figsize=(2.6 * cols, 2.8), squeeze=False)
    for ax, (epoch, cam) in zip(axes[0], cams):
        ax.imshow(image)
        ax.imshow(cam, alpha=0.5, cmap="jet", vmin=0, vmax=1)
        ax.set_title(f"epoch {epoch}", fontsize=8)
        ax.axis("off")
    epochs = [e for e, _ in preds]
    norm = Normalize(min(epochs, default=0), max(epochs, default=1) + 1e-6)
    curves = [(f"E{e}", p, cm.viridis(norm(e))) for e, p in preds]
    _bev(axes[0, -1], gt, curves, title="probe predictions per epoch" if preds else "future trajectory")
    if preds:
        axes[0, -1].legend(fontsize=5, loc="upper right")
    fig.suptitle(f"Sample {sample}", fontsize=10)
    fig.tight_layout()
    return fig


def spectrum_figure(spectra: list):
    """spectra: list of (epoch, {embedding name: normalized singular values})"""
    names = list(spectra[-1][1].keys())
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3.5), squeeze=False)
    norm = Normalize(spectra[0][0], spectra[-1][0] + 1e-6)
    for ax, name in zip(axes[0], names):
        for epoch, spec in spectra:
            ax.semilogy(spec[name], color=cm.viridis(norm(epoch)), linewidth=1, label=f"E{epoch}")
        ax.set_title(f"{name}: singular value spectrum", fontsize=9)
        ax.set_xlabel("component", fontsize=8)
        ax.set_ylabel("normalized singular value", fontsize=8)
        ax.grid(alpha=0.3)
    if len(spectra) <= 10:
        axes[0, -1].legend(fontsize=6)
    else:
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes[0, -1], label="epoch")
    fig.tight_layout()
    return fig


def pca_figure(z: torch.Tensor, lateral: np.ndarray, heading: np.ndarray, epoch: int, name: str = "ctx"):
    """2D PCA of the embeddings colored by the final lateral offset and the heading change of the trajectory"""
    z = z.float() - z.float().mean(dim=0)
    _, s, v = torch.linalg.svd(z, full_matrices=False)
    xy = (z @ v[:2].T).cpu().numpy()
    explained = (s[:2] ** 2 / (s**2).sum()).cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, values, label in zip(axes, (lateral, np.degrees(heading)), ("final lateral offset [m]", "heading change [deg]")):
        lim = np.percentile(np.abs(values), 95) + 1e-6
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=values, cmap="coolwarm", vmin=-lim, vmax=lim, s=8)
        fig.colorbar(sc, ax=ax, label=label)
        ax.set_xlabel(f"PC1 ({explained[0]:.0%})", fontsize=8)
        ax.set_ylabel(f"PC2 ({explained[1]:.0%})", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Epoch {epoch}: PCA of the {name} embedding (left turns red, right turns blue)", fontsize=10)
    fig.tight_layout()
    return fig


CURVE_GROUPS = (
    ("pretext loss", ("train_loss",)),
    ("downstream validation MSE", ("val_loss3s", "val_loss5s")),
    ("effective rank (RankMe)", ("val_rank_img_embed", "val_rank_ctx", "val_rank_img_z")),
    ("kNN trajectory R2 (higher is better)", ("knn_traj_r2_img_embed", "knn_traj_r2_ctx")),
    ("Grad-CAM", ("cam_top_fraction", "cam_entropy", "cam_change")),
)


def curves_figure(history: list):
    """history: list of per-epoch dicts. Missing values (e.g. epochs without validation) are skipped"""
    fig, axes = plt.subplots(1, len(CURVE_GROUPS), figsize=(4.2 * len(CURVE_GROUPS), 3.3))
    for ax, (title, keys) in zip(axes, CURVE_GROUPS):
        for key in keys:
            points = [(h["epoch"], h[key]) for h in history if h.get(key) is not None]
            if points:
                ax.plot(*zip(*points), "-o", markersize=3, label=key)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=6)
    fig.tight_layout()
    return fig
