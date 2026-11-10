"""Navigation dataset for VANP, read from trajectory folders (SCAND, MuSoHu, ...) in the Hydra on-disk format.

Expected layout:  root/<dataset_name>/<trajectory>/{*.pkl, rgb/<int>.jpg}   (or root/<trajectory>/...)
where the pickle holds world-frame "position" (M, 2|3), "yaw" (M,) and optionally "vw" (M, 2). Several roots can be
combined. The trajectories of each root are cached in a pickle (inside the root, or in `cache_dir`) the first time it
is read; the observation/prediction windows are built at init, so the cache stays valid for any obs_len/pred_len.
"""

import errno
import hashlib
import os
import time
from collections import Counter
from pathlib import Path
import pickle
from typing import Optional, Union

import cv2
from PIL import Image, ImageFilter
import numpy as np
import math
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF
from torch.utils.data import Dataset

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# OpenCV's own thread pool inside every DataLoader worker oversubscribes the CPU
cv2.setNumThreads(0)

# errors a network filesystem (sshfs, NFS) can return transiently under many concurrent readers; ENOENT is included
# because sshfs reports some failed opens as "file not found"
TRANSIENT_ERRNOS = {errno.ENOENT, errno.EIO, errno.EAGAIN, errno.EINTR, errno.EMFILE, errno.ENFILE, errno.ESTALE,
                    errno.EACCES, errno.ECONNRESET, errno.ETIMEDOUT}


def imread(address: str, retries: int = 6) -> Image.Image:
    """Reads an image as RGB.

    The bytes are read in Python, so a failure raises the real OS error (instead of OpenCV's generic "can't open/read
    file" and a None image), and transient failures of network filesystems are retried with exponential backoff
    (0.1 s ... 3.2 s, about 6 s in total).
    """
    for attempt in range(retries + 1):
        try:
            with open(address, "rb") as f:
                buffer = np.frombuffer(f.read(), dtype=np.uint8)
            if buffer.size == 0:
                raise OSError(errno.EIO, "empty read", address)
            img = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise OSError(errno.EIO, "cannot decode the image (corrupt or truncated read)", address)
            break
        except OSError as e:
            if e.errno not in TRANSIENT_ERRNOS or attempt == retries:
                raise OSError(e.errno, f"{e.strerror} (pid {os.getpid()}, {attempt + 1} attempts)", address) from e
            time.sleep(0.1 * 2**attempt)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_ego_frame(points: np.ndarray, current: np.ndarray, yaw0: float, spacing: float = 1.0) -> np.ndarray:
    """World positions (..., 2) -> frame of the robot at `current` with heading `yaw0` (x forward, y left)"""
    rot = np.array([[np.cos(yaw0), -np.sin(yaw0)], [np.sin(yaw0), np.cos(yaw0)]], dtype=np.float32)
    return ((points - current) @ rot * spacing).astype(np.float32)


def goal_features(goal: np.ndarray, goal_max_dist: float) -> torch.Tensor:
    """Ego-frame goal position (2,) -> policy goal input (cos, sin, distance / goal_max_dist)"""
    theta = math.atan2(goal[1], goal[0])
    return torch.tensor(
        [math.cos(theta), math.sin(theta), float(np.linalg.norm(goal)) / goal_max_dist], dtype=torch.float32
    )


def build_eval_transform(resize) -> transforms.Compose:
    """Un-augmented image transform used for validation and inference"""
    return transforms.Compose(
        [
            transforms.Resize(list(resize), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


CACHE_VERSION = 2  # v2: frame paths are stored relative to the root


def load_trajectories(
    root: str,
    original_data_frequency_hz: float,
    sampling_frequency_hz: float,
    cache_dir: Optional[str] = None,
    verbose: bool = True,
) -> list:
    """Loads (and caches) every trajectory under `root`, temporally sub-sampled to `sampling_frequency_hz`.

    Each trajectory: {"name", "traj", "position" (M, 2), "yaw" (M,), "vw" (M, 2), "frames" [M paths]}.
    When the trajectory pickle has no "vw", it is derived from the poses (forward speed and yaw rate).
    The cache is stored in the root, or in `cache_dir` (e.g. a local disk when the data is on a network filesystem).
    The cache holds frame paths relative to the root, so it stays valid when the same data is mounted at another path
    (e.g. a cluster path and an sshfs mount of it); the returned paths are absolute.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset root '{root}' does not exist on this machine (host {os.uname().nodename})!")
    temporal_step = max(1, round(original_data_frequency_hz / sampling_frequency_hz))
    name = f"vanp_cache_v{CACHE_VERSION}_orig{original_data_frequency_hz}_freq{sampling_frequency_hz}.pkl"
    if cache_dir is None:
        cache_path = root_path / name
    else:
        # one cache per root in the shared directory
        root_id = hashlib.md5(str(root_path.resolve()).encode()).hexdigest()[:8]
        cache_path = Path(cache_dir) / f"{root_path.resolve().name}_{root_id}_{name}"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        if verbose:
            print(f"Loading trajectory cache: {cache_path}")
        with cache_path.open("rb") as f:
            return resolve_frames(pickle.load(f), root_path)

    if verbose:
        print(f"Cache not found. Processing trajectories and creating cache at: {cache_path}")
    trajectory_dirs = sorted(p for p in root_path.glob("*/*") if p.is_dir() and (p / "rgb").exists())
    if not trajectory_dirs:
        trajectory_dirs = sorted(p for p in root_path.glob("*") if p.is_dir() and (p / "rgb").exists())

    trajectories = []
    for traj_dir in trajectory_dirs:
        try:
            metadata_path = next(traj_dir.glob("*.pkl"))
        except StopIteration:
            continue
        with metadata_path.open("rb") as f:
            traj_data = pickle.load(f)

        all_frames = sorted((traj_dir / "rgb").iterdir(), key=lambda x: int(x.name.split(".")[0]))
        traj_len = min(len(traj_data["position"]), len(traj_data["yaw"]), len(all_frames))
        if traj_len < 2 * temporal_step:
            continue

        sl = slice(0, traj_len, temporal_step)
        position = np.asarray(traj_data["position"])[sl, :2].astype(np.float32)
        yaw = np.asarray(traj_data["yaw"])[sl].astype(np.float32)
        if "vw" in traj_data:
            vw = np.asarray(traj_data["vw"])[:traj_len][sl, :2].astype(np.float32)
        else:
            # forward speed and yaw rate between consecutive poses; the last step is repeated
            c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
            d = np.diff(position, axis=0)
            v = (c * d[:, 0] + s * d[:, 1]) * sampling_frequency_hz
            w = wrap_angle(np.diff(yaw)) * sampling_frequency_hz
            vw = np.stack([np.append(v, v[-1]), np.append(w, w[-1])], axis=-1).astype(np.float32)
        trajectories.append({
            "name": traj_dir.parent.name if traj_dir.parent != root_path else root_path.name,
            "traj": traj_dir.name,
            "position": position,
            "yaw": yaw,
            "vw": vw,
            "frames": [str(p.relative_to(root_path)) for p in all_frames[sl]],
        })
    if not trajectories:
        raise RuntimeError(
            f"No trajectory found in '{root}': expected root/<dataset>/<trajectory>/{{*.pkl, rgb/}} or "
            f"root/<trajectory>/{{*.pkl, rgb/}}"
        )

    # write atomically, so a reader never sees a partial file
    tmp_path = cache_path.with_suffix(f".tmp{os.getpid()}")
    with tmp_path.open("wb") as f:
        pickle.dump(trajectories, f)
    os.replace(tmp_path, cache_path)
    return resolve_frames(trajectories, root_path)


def resolve_frames(trajectories: list, root_path: Path) -> list:
    """Turns the cached (root-relative) frame paths into absolute paths under `root_path`"""
    root = str(root_path.absolute())
    return [{**t, "frames": [os.path.join(root, f) for f in t["frames"]]} for t in trajectories]


def split_trajectories(trajectories: list, split: str, val_ratio: float, seed: int) -> list:
    """Deterministic train/val split by whole trajectories (never by window, so no frame is shared), done per
    dataset name so every dataset is represented in both splits."""
    if split == "all":
        return trajectories
    assert split in ("train", "val"), f"split can be 'all', 'train' or 'val', given {split}!"
    selected = []
    names = sorted({t["name"] for t in trajectories})
    for name in names:
        trajs = sorted((t for t in trajectories if t["name"] == name), key=lambda t: t["traj"])
        perm = np.random.default_rng(seed).permutation(len(trajs))
        n_val = int(round(val_ratio * len(trajs)))
        if len(trajs) > 1:
            n_val = min(max(n_val, 1), len(trajs) - 1)
        val_idx = set(perm[:n_val].tolist())
        selected += [t for i, t in enumerate(trajs) if (i in val_idx) == (split == "val")]
    return selected


def quadratic_residual(points: np.ndarray) -> np.ndarray:
    """Residual of a per-axis quadratic fit over time, (N, T, 2) -> (N,). Same as utils.parser_utils.poly_fit."""
    T = points.shape[1]
    t = np.arange(T, dtype=np.float64)
    A = np.stack([np.ones(T), t, t**2], axis=1)
    projection = np.eye(T) - A @ np.linalg.pinv(A)
    residual = np.einsum("ij,njk->nik", projection, points.astype(np.float64))
    return (residual**2).sum(axis=(1, 2))


class ClipAugment:
    """Augments a whole clip (past frames + future frame) consistently.

    Geometry (crop box and horizontal flip) is sampled once per clip so the frames stay temporally coherent and the
    flip can be mirrored on the actions. Photometric parameters are sampled per call site, so the caller decides which
    frames share them (the history shares one set, the future frame gets its own to avoid a color shortcut).
    """

    def __init__(
        self,
        size: Union[list, tuple],
        scale: Union[list, tuple] = (0.6, 1.0),
        ratio_jitter: float = 0.1,  # crop aspect ratio stays within +-10% of the native one
        flip_p: float = 0.5,
        jitter: Union[list, tuple] = (0.4, 0.4, 0.2, 0.1),  # brightness, contrast, saturation, hue
        jitter_p: float = 0.8,
        grayscale_p: float = 0.2,
        autocontrast_p: float = 0.2,
        blur_p: float = 0.2,
        solarize_p: float = 0.0,
    ):
        self.size = list(size)
        self.scale = tuple(scale)
        self.ratio_jitter = ratio_jitter
        self.flip_p = flip_p
        b, c, s, h = jitter
        self.jitter_ranges = ([max(0.0, 1 - b), 1 + b], [max(0.0, 1 - c), 1 + c], [max(0.0, 1 - s), 1 + s], [-h, h])
        self.jitter_p = jitter_p
        self.grayscale_p = grayscale_p
        self.autocontrast_p = autocontrast_p
        self.blur_p = blur_p
        self.solarize_p = solarize_p

    def sample_geometry(self, img: Image.Image) -> dict:
        native = img.width / img.height
        ratio = (native * (1 - self.ratio_jitter), native * (1 + self.ratio_jitter))
        crop = transforms.RandomResizedCrop.get_params(img, self.scale, ratio)
        return {"crop": crop, "flip": bool(torch.rand(1) < self.flip_p)}

    def sample_photometric(self) -> dict:
        return {
            "jitter": transforms.ColorJitter.get_params(*self.jitter_ranges) if torch.rand(1) < self.jitter_p else None,
            "grayscale": bool(torch.rand(1) < self.grayscale_p),
            "autocontrast": bool(torch.rand(1) < self.autocontrast_p),
            "blur": float(torch.empty(1).uniform_(0.1, 2.0)) if torch.rand(1) < self.blur_p else None,
            "solarize": bool(torch.rand(1) < self.solarize_p),
        }

    def __call__(self, img: Image.Image, geometry: dict, photometric: dict) -> torch.Tensor:
        img = TF.resized_crop(img, *geometry["crop"], self.size, interpolation=transforms.InterpolationMode.BICUBIC,
                              antialias=True)
        if geometry["flip"]:
            img = TF.hflip(img)
        if photometric["autocontrast"]:
            img = TF.autocontrast(img)
        if photometric["jitter"] is not None:
            order, brightness, contrast, saturation, hue = photometric["jitter"]
            for fn_id in order:
                if fn_id == 0:
                    img = TF.adjust_brightness(img, brightness)
                elif fn_id == 1:
                    img = TF.adjust_contrast(img, contrast)
                elif fn_id == 2:
                    img = TF.adjust_saturation(img, saturation)
                elif fn_id == 3:
                    img = TF.adjust_hue(img, hue)
        if photometric["grayscale"]:
            img = TF.rgb_to_grayscale(img, num_output_channels=3)
        if photometric["blur"] is not None:
            img = img.filter(ImageFilter.GaussianBlur(photometric["blur"]))
        if photometric["solarize"]:
            img = TF.solarize(img, 128)
        return TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)


class SocialNavDataset(Dataset):
    def __init__(
        self,
        root: Union[str, list],
        train: bool = True,
        obs_len: int = 6,
        pred_len: int = 20,
        original_data_frequency_hz: float = 4,
        sampling_frequency_hz: float = 4,
        sample_stride: int = 1,  # stride between consecutive windows of a trajectory
        split: str = "all",  # 'all', 'train' or 'val' (split by trajectory)
        val_ratio: float = 0.2,  # share of the trajectories of each dataset used for validation
        split_seed: int = 0,
        max_step_m: float = 5.0,  # windows with a larger step between frames are localization glitches -> dropped
        resize: Union[list, tuple] = (224, 224),
        metric_waypoint_spacing: float = 1.0,
        only_non_linear: bool = False,
        linear_threshold: float = 0.03,  # minimum quadratic-fit residual of the future path to be non-linear
        min_travel: float = 0.0,  # drop samples whose future path is shorter than this (meters); 0 disables
        future_frame_idx: int = 12,  # which future frame is the vision target; 12 is 3 seconds at 4Hz
        goal_max_dist: float = 10.0,  # meters, used to scale the goal distance
        augment: Optional[dict] = None,
        cache_dir: Optional[str] = None,  # where to store the trajectory caches; None stores them inside each root
        verbose: bool = True,  # print the dataset summary (disable on all but one process when training on GPUs)
    ):
        """Dataloader for social navigation task

        root (str | list): one or several dataset roots (see the module docstring for the layout)
        """
        self.resize = list(resize)
        self.metric_waypoint_spacing = metric_waypoint_spacing
        self.train = train
        self.obs_len, self.pred_len = obs_len, pred_len
        self.future_frame_idx = future_frame_idx
        self.goal_max_dist = goal_max_dist
        assert 0 <= future_frame_idx < pred_len, "future_frame_idx must index a frame of the prediction window"
        # read the trajectories of every root (cached), and keep the requested split
        roots = [root] if isinstance(root, (str, Path)) else list(root)
        trajectories = []
        for r in roots:
            trajectories += load_trajectories(
                str(r), original_data_frequency_hz, sampling_frequency_hz, cache_dir, verbose
            )
        self.trajectories = split_trajectories(trajectories, split, val_ratio, split_seed)

        # define transformations
        self.augment = ClipAugment(self.resize, **(augment or {}))
        self.transform = build_eval_transform(self.resize)

        # windows of obs_len + pred_len frames. Per window: the ego-frame future path and the heading change, used for
        # filtering, balancing and the normalization statistics
        seq_len = obs_len + pred_len
        windows, ego_future, heading_change, residual, valid = [], [], [], [], []
        for traj_idx, traj in enumerate(self.trajectories):
            starts = np.arange(0, len(traj["position"]) - seq_len + 1, sample_stride)
            if len(starts) == 0:
                continue
            steps = np.arange(seq_len)
            position = traj["position"][starts[:, None] + steps]  # (n, seq_len, 2)
            yaw = traj["yaw"][starts[:, None] + steps]  # (n, seq_len)
            current, yaw0 = position[:, obs_len - 1 : obs_len], yaw[:, obs_len - 1 : obs_len]
            c, s = np.cos(yaw0), np.sin(yaw0)
            delta = position[:, obs_len:] - current
            ego_future.append(np.stack([c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1]],
                                       axis=-1) * metric_waypoint_spacing)
            heading_change.append(np.abs(wrap_angle(yaw[:, obs_len:] - yaw0)).max(axis=1))
            residual.append(quadratic_residual(position[:, obs_len:]))
            step_norm = np.linalg.norm(np.diff(position, axis=1), axis=-1)
            valid.append(np.isfinite(position).all(axis=(1, 2)) & np.isfinite(yaw).all(axis=1)
                         & (np.nan_to_num(step_norm, nan=np.inf) <= max_step_m).all(axis=1))
            windows.append(np.stack([np.full_like(starts, traj_idx), starts], axis=1))
        if not windows:
            raise RuntimeError(f"No window of {seq_len} frames found in {roots} (split '{split}')!")
        self.windows = np.concatenate(windows)  # (N, 2): trajectory index, start frame
        self._ego_future = np.concatenate(ego_future).astype(np.float32)  # (N, pred_len, 2)
        self._heading_change = np.concatenate(heading_change).astype(np.float32)  # (N,)

        keep = np.concatenate(valid)
        if only_non_linear:
            keep &= np.concatenate(residual) >= linear_threshold
        if min_travel > 0:
            # static sequences (no change between frames) carry no information for the pretext task
            steps = np.diff(self._ego_future, axis=1, prepend=np.zeros_like(self._ego_future[:, :1]))
            keep &= np.linalg.norm(steps, axis=-1).sum(axis=1) >= min_travel
        self.indices = np.nonzero(keep)[0]

        counts = Counter(self.trajectories[t]["name"] for t in self.windows[self.indices, 0])
        if verbose:
            print(f"SocialNavDataset({split}): {len(self.indices)} windows (of {len(self.windows)}) from "
                  f"{len(self.trajectories)} trajectories | per dataset: {dict(sorted(counts.items()))}")

    def __len__(self):
        return len(self.indices)

    def action_stats(self) -> dict:
        """Per-dimension mean/std of the ego-frame future positions and velocities, used to standardize actions"""
        positions = self._ego_future[self.indices].reshape(-1, 2)
        vw = np.concatenate([
            self.trajectories[t]["vw"][s + self.obs_len : s + self.obs_len + self.pred_len]
            for t, s in self.windows[self.indices]
        ])
        return {
            "xy": (positions.mean(0), positions.std(0) + 1e-6),
            "vw": (vw.mean(0), vw.std(0) + 1e-6),
        }

    def sample_weights(self, balance_power: float = 0.5, n_bins: int = 10, max_heading: float = math.pi / 2):
        """Inverse-frequency weights over bins of heading change, so turning samples are not drowned by straight ones.

        balance_power = 0 gives uniform sampling and 1 fully balances the bins.
        """
        heading = np.clip(self._heading_change[self.indices], 0, max_heading)
        bins = np.minimum((heading / max_heading * n_bins).astype(int), n_bins - 1)
        counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
        weights = (1.0 / counts[bins]) ** balance_power
        return torch.as_tensor(weights / weights.sum(), dtype=torch.double)

    def __getitem__(self, i):
        """Return a sample in the form: (uuid, image, action)"""
        idx = int(self.indices[i])
        traj_idx, start = (int(x) for x in self.windows[idx])
        traj = self.trajectories[traj_idx]
        past, future = slice(start, start + self.obs_len), slice(start + self.obs_len, start + self.obs_len + self.pred_len)
        past_imgs = [imread(p) for p in traj["frames"][past]]
        future_img = imread(traj["frames"][start + self.obs_len + self.future_frame_idx])
        # un-augmented, resized copy of the current frame for visualization
        original_frame = np.asarray(TF.resize(past_imgs[-1], self.resize, antialias=True), dtype=np.float32) / 255.0

        flip = False
        if self.train:
            geometry = self.augment.sample_geometry(past_imgs[-1])
            flip = geometry["flip"]
            photometric = self.augment.sample_photometric()
            past_frames = [self.augment(img, geometry, photometric) for img in past_imgs]
            future_frame = self.augment(future_img, geometry, self.augment.sample_photometric())
        else:
            past_frames = [self.transform(img) for img in past_imgs]
            future_frame = self.transform(future_img)

        past_positions, future_positions = traj["position"][past], traj["position"][future]
        past_yaw, future_yaw = traj["yaw"][past], traj["yaw"][future]
        past_vw, future_vw = traj["vw"][past].copy(), traj["vw"][future].copy()

        # express everything in the ego frame of the current observation
        current, yaw0 = past_positions[-1].copy(), past_yaw[-1]
        past_positions = to_ego_frame(past_positions, current, yaw0, self.metric_waypoint_spacing)
        future_positions = to_ego_frame(future_positions, current, yaw0, self.metric_waypoint_spacing)
        past_yaw = wrap_angle(past_yaw - yaw0).astype(np.float32)
        future_yaw = wrap_angle(future_yaw - yaw0).astype(np.float32)

        if flip:
            # a mirrored image means a mirrored trajectory: left turns become right turns
            past_positions[:, 1] *= -1
            future_positions[:, 1] *= -1
            past_yaw *= -1
            future_yaw *= -1
            past_vw[:, 1] *= -1
            future_vw[:, 1] *= -1

        # how many steps to reach the goal? deterministic per sample during validation
        low, high = len(future_positions) // 2, len(future_positions)
        if self.train:
            dt = int(np.random.randint(low, high))
        else:
            dt = int(np.random.default_rng(idx).integers(low, high))
        goal_direction = goal_features(future_positions[dt], self.goal_max_dist)

        return {
            "past_positions": past_positions,  # (Obs_len, 2)
            "future_positions": future_positions,  # (Pred_len, 2)
            "past_yaw": past_yaw,  # (Obs_len, ) relative to the current heading
            "future_yaw": future_yaw,  # (Pred_len, ) relative to the current heading
            "past_vw": past_vw,  # (Obs_len, 2)
            "future_vw": future_vw,  # (Pred_len, 2)
            "past_frames": past_frames,
            "original_frame": original_frame,
            "future_frame": future_frame,
            "goal_direction": goal_direction,
            "dt": torch.tensor([1 - (1 / dt)], dtype=torch.float32),  # normalize the time
            # provenance, for debugging and to identify the fixed visualization samples
            "dataset": traj["name"],
            "traj": traj["traj"],
            "start": start,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect (and cache) VANP dataset roots")
    parser.add_argument("root", nargs="+")
    parser.add_argument("--obs-len", type=int, default=6)
    parser.add_argument("--pred-len", type=int, default=20)
    parser.add_argument("--freq", type=float, default=4, help="original and sampling frequency in Hz")
    args = parser.parse_args()
    ds = SocialNavDataset(args.root, train=False, obs_len=args.obs_len, pred_len=args.pred_len,
                          original_data_frequency_hz=args.freq, sampling_frequency_hz=args.freq)
    if len(ds) > 0:
        s = ds[0]
        print({k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in s.items() if k != "past_frames"})
