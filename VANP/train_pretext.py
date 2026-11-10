from pathlib import Path
from datetime import datetime
import sys
import argparse
import json
import math
from functools import partial
import copy

try:
    sys.path.append(str(Path(".").resolve()))
except Exception as e:
    raise RuntimeError("Can't append root directory of the project to the path") from e

from rich import print
import comet_ml
from comet_ml.integration.pytorch import log_model, watch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler, default_collate
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from omegaconf import OmegaConf
from icecream import ic, install

from VANP.model.builder import build_models
from VANP.model.policynet import TransformerPolicy
from model.dataloader import SocialNavDataset, IMAGENET_MEAN, IMAGENET_STD
from utils.nn import (
    check_grad_norm,
    save_checkpoint,
    load_checkpoint,
    collapse_metrics,
)
from utils.helpers import get_conf, timeit
from utils.loss import EndToEndLoss, barlow_loss, vicreg_loss
from utils import visualization as viz


class Learner:
    def __init__(self, cfg_dir: str):
        # load config file and initialize the logger and the device
        self.cfg = get_conf(cfg_dir)
        self.cfg.directory.model_name = self.cfg.logger.experiment_name
        self.cfg.directory.model_name += f"-{self.cfg.model.img_backbone.name}-{self.cfg.train_params.loss}-{'pretrained' if self.cfg.model.img_backbone.pretrained else 'random'}-{datetime.now():%m-%d-%H-%M}"
        self.cfg.logger.experiment_name = self.cfg.directory.model_name
        self.cfg.directory.save = str(
            Path(self.cfg.directory.save) / self.cfg.directory.model_name
        )
        assert self.cfg.train_params.mixed_precision in ("no", "bf16"), "mixed_precision can be either 'no' or 'bf16'"
        # Accelerate handles the device, multi-GPU (DDP), mixed precision and gradient accumulation
        self.accelerator = Accelerator(
            cpu=self.cfg.train_params.device == "cpu",
            mixed_precision=self.cfg.train_params.mixed_precision,
            gradient_accumulation_steps=self.cfg.train_params.accumulation_steps,
            # the reconstruction head of the action encoder is not used by the pretext loss
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        )
        self.device = self.accelerator.device
        self.is_main = self.accelerator.is_main_process
        if self.cfg.train_params.debug:
            install()
            ic.enable()
            ic.configureOutput(prefix=lambda: f"{datetime.now():%Y-%m-%d %H:%M:%S} |> ")
            torch.autograd.set_detect_anomaly(True)
            self.cfg.logger.disabled = True
        else:
            ic.disable()
        matplotlib.use("Agg")
        self.logger = self.init_logger(self.cfg.logger)
        # the config as loaded (build_models edits self.cfg in place); stored in the checkpoints
        self.raw_cfg = copy.deepcopy(self.cfg)
        # checkpoints, visualizations, metric logs and the config all live in the checkpoint directory
        self.viz_dir = Path(self.cfg.directory.save) / "visualizations"
        if self.is_main:
            self.viz_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(self.cfg, Path(self.cfg.directory.save) / "config.yaml")
        # fix the seed for reproducibility
        set_seed(self.cfg.train_params.seed)
        torch.backends.cudnn.benchmark = True
        # creating dataset interface and dataloader for trained data
        self.data, self.val_data = self.init_dataloader()
        # create model and initialize its weights and move them to the device
        self.model, self.pretext_model = self.init_model(self.cfg.model)
        self.update_weights()
        self.logger.log_code(folder="./VANP/model")
        # if self.is_main:
        #     watch(self.pretext_model, log_step_interval=100)
        num_params = [x.numel() for x in self.pretext_model.parameters()]
        trainable_params = [x.numel() for x in self.model.parameters() if x.requires_grad]
        self.accelerator.print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} - Number of pretext parameters: {sum(num_params) / 1e6:.2f}M"
        )
        self.accelerator.print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} - Number of trainable downstream parameters: {sum(trainable_params) / 1e6:.2f}M"
        )
        # initialize the optimizers. The pretext optimizer owns every pretext parameter (the visual encoder included);
        # frozen parts simply receive no gradient. The downstream optimizer only owns the unfrozen probe parameters.
        self.optimizer = torch.optim.AdamW(self.pretext_model.parameters(), **self.cfg.adamw)
        self.optimizer_dt = torch.optim.SGD(
            [p for p in self.model.parameters() if p.requires_grad], **self.cfg.sgd
        )
        # criterion
        self.criterion = (
            partial(barlow_loss, **self.cfg.barlow_loss)
            if self.cfg.train_params.loss == "barlow"
            else partial(vicreg_loss, **self.cfg.vicreg_loss)
        )
        self.criterion_dt = EndToEndLoss(
            self.cfg.train_params.loss_type_dt, self.cfg.train_params.temp_loss_lambda
        )
        # the downstream optimizer is not prepared: its steps must not be skipped by the pretext gradient accumulation
        self.pretext_model, self.model, self.optimizer, self.data, self.val_data = self.accelerator.prepare(
            self.pretext_model, self.model, self.optimizer, self.data, self.val_data
        )
        # learning rate schedule of the pretext task (linear warmup + cosine decay), stepped per optimizer step
        self.steps_per_epoch = math.ceil(len(self.data) / self.cfg.train_params.accumulation_steps)
        self.total_steps = self.steps_per_epoch * self.cfg.train_params.epochs
        self.warmup_steps = self.steps_per_epoch * self.cfg.train_params.warmup_epochs
        # if resuming, load the checkpoint
        self.if_resume()

    def train(self):
        """Trains the model"""

        while self.epoch <= self.cfg.train_params.epochs:
            running_loss = []
            pretext_model = self.accelerator.unwrap_model(self.pretext_model)

            # unfreeze the weights
            if (
                pretext_model.freeze_action_backbone
                and self.cfg.train_params.unfreeze_after > 0
                and self.epoch >= self.cfg.train_params.unfreeze_after
            ):
                self.accelerator.print(f"{datetime.now():%Y-%m-%d %H:%M:%S} - UNFREEZING action encoder!")
                pretext_model.freeze_action_backbone = False
            self.pretext_model.train()
            bar = tqdm(
                self.data,
                desc=f"Epoch {self.epoch:03}/{self.cfg.train_params.epochs:03}, training: ",
                disable=not self.is_main,
            )
            for data in bar:
                self.iteration += 1
                with self.logger.train():
                    (loss, terms, grad_norm, out), t_train = self.forward_batch(data)
                    t_train /= self.cfg.dataloader.batch_size
                    running_loss.append(loss)

                    bar.set_postfix(loss=loss, Grad_Norm=grad_norm, Time=t_train, **terms)
                    metrics = {"batch_loss": loss, "lr": self.optimizer.param_groups[0]["lr"], **terms}
                    if grad_norm is not None:
                        metrics["grad_norm"] = grad_norm
                    if self.iteration % self.cfg.train_params.diagnostics_every == 0:
                        # collapse diagnostics on the local batch
                        for name in ("img_embed", "ctx", "img_z", "action_z"):
                            for key, value in collapse_metrics(out[name]).items():
                                metrics[f"{key}_{name}"] = value
                    self.logger.log_metrics(metrics, epoch=self.epoch, step=self.iteration)

            bar.close()
            # average loss for an epoch
            self.e_loss.append(np.mean(running_loss))  # epoch loss
            self.accelerator.print(
                f"{datetime.now():%Y-%m-%d %H:%M:%S} Epoch {self.epoch:03}, "
                + f"Iteration {self.iteration:05} summary: train Loss: {self.e_loss[-1]:.2f}"
            )

            self.logger.log_metrics(
                {
                    "train_loss": self.e_loss[-1],
                },
                epoch=self.epoch,
                step=self.iteration,
            )
            # everything measured this epoch; stored in metrics_history.json and in checkpoints.json
            record = {
                "epoch": self.epoch,
                "iteration": self.iteration,
                "train_loss": self.e_loss[-1],
                "lr": self.optimizer.param_groups[0]["lr"],
            }
            save_now, is_best = False, False

            # train downstream task every train_dt epochs
            if self.epoch % self.cfg.train_params.train_dt == 0:
                # update the model
                self.update_weights()
                for i in range(self.cfg.train_params.dt_epochs):  # train downstream head
                    # load data again
                    bar = tqdm(
                        self.data,
                        desc=f"Epoch {self.epoch:03}/{self.cfg.train_params.epochs:03}, training downstream: ",
                        disable=not self.is_main,
                    )
                    running_loss_dt = []
                    for data in bar:
                        self.iteration += 1
                        (loss, grad_norm), t_train = self.forward_batch_dt(data)
                        t_train /= self.cfg.dataloader.batch_size
                        running_loss_dt.append(loss)

                        bar.set_postfix(
                            LossDT=loss, Grad_NormDT=grad_norm, Time=t_train
                        )

                        self.logger.log_metrics(
                            {
                                "batch_lossDT": loss,
                                "grad_normDT": grad_norm,
                            },
                            epoch=self.epoch,
                            step=self.iteration,
                        )

                    bar.close()
                # validate on val set
                (val_loss3s, val_loss5s), t = self.validate()
                t /= len(self.val_data.dataset)

                # average downstream loss for an epoch
                self.e_loss_dt.append(np.mean(running_loss_dt))  # epoch loss
                self.accelerator.print(
                    f"{datetime.now():%Y-%m-%d %H:%M:%S} Epoch {self.epoch:03}, "
                    + f"Iteration {self.iteration:05} summary: "
                    + f"Val loss3s: {val_loss3s:.2f}"
                    + f"\t| Val loss5s: {val_loss5s:.2f}"
                    + f"\t| time: {t:.3f} seconds\n"
                )

                self.logger.log_metrics(
                    {
                        "train_lossDT": self.e_loss_dt[-1],
                        "val_loss3s": val_loss3s,
                        "val_loss5s": val_loss5s,
                        "time": t,
                    },
                    epoch=self.epoch,
                    step=self.iteration,
                )

                record.update(
                    {"train_lossDT": self.e_loss_dt[-1], "val_loss3s": val_loss3s, "val_loss5s": val_loss5s}
                )
                is_best = val_loss5s < self.best and self.epoch >= self.cfg.train_params.start_saving_best
                if is_best:
                    self.best = val_loss5s
                save_now = self.epoch % self.cfg.train_params.save_every == 0 or is_best

            if self.epoch % self.cfg.train_params.visualize_every == 0 and self.is_main:
                self.visualize(data, record)
            if self.is_main:
                self.history.append(record)
                self.write_history()
            if save_now:
                self.save(is_best=is_best, record=record)

            self.epoch += 1
        self.accelerator.print(f"{datetime.now():%Y-%m-%d %H:%M:%S} - Training is DONE!")
        self.accelerator.end_training()

    def get_future_actions(self, data) -> torch.Tensor:
        """Returns the future actions in the format selected by the config (B, pred_len, action_size)"""
        if self.cfg.model.action_type == "vw":
            future_actions = data["future_vw"].to(device=self.device).clone()
            future_actions[:, :, 1] = (
                future_actions[:, :, 1] * self.cfg.train_params.vw_scaling_factor
            )
        elif self.cfg.model.action_type == "xy":
            future_actions = data["future_positions"].to(device=self.device)
            future_yaw = data["future_yaw"].to(device=self.device).unsqueeze(-1)
            if self.cfg.model.action_size == 3:
                future_actions = torch.cat([future_actions, future_yaw], dim=-1)
            elif self.cfg.model.action_size == 4:
                future_actions = torch.cat([future_actions, torch.sin(future_yaw), torch.cos(future_yaw)], dim=-1)
        return future_actions

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Standardizes the first two action dims with the training set statistics (input to the action encoder)"""
        return torch.cat([(actions[..., :2] - self.action_mean) / self.action_std, actions[..., 2:]], dim=-1)

    def adjust_learning_rate(self):
        """Linear warmup followed by cosine decay, per optimizer step"""
        base_lr = self.cfg.adamw.lr
        if self.opt_step < self.warmup_steps:
            lr = base_lr * (self.opt_step + 1) / self.warmup_steps
        else:
            progress = (self.opt_step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            min_lr = base_lr * self.cfg.train_params.min_lr_ratio
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    @timeit
    def forward_batch(self, data):
        """Forward pass of a batch"""
        past_frames = [x.to(self.device, memory_format=torch.channels_last) for x in data["past_frames"]]
        future_frame = data["future_frame"].to(device=self.device, memory_format=torch.channels_last)
        future_actions = self.normalize_actions(self.get_future_actions(data))
        # the action term can be ramped in while the action encoder warms up
        action_weight = 1 - self.cfg.train_params.loss_lambda
        if self.cfg.train_params.action_loss_ramp_epochs > 0:
            action_weight *= min(1.0, self.epoch / self.cfg.train_params.action_loss_ramp_epochs)

        grad_norm = None
        with self.accelerator.accumulate(self.pretext_model):
            # forward, backward
            out = self.pretext_model(past_frames, future_frame, future_actions)
            loss_vision, terms_v = self.criterion(out["img_z"], out["future_frame_z"])
            loss_action, terms_a = self.criterion(out["img_z"], out["action_z"])
            loss = self.cfg.train_params.loss_lambda * loss_vision + action_weight * loss_action
            # backward divides the loss by the number of accumulation steps
            self.accelerator.backward(loss)
            if self.accelerator.sync_gradients:
                # clip and log only when the accumulated gradient is complete
                if self.cfg.train_params.grad_clipping > 0:
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.pretext_model.parameters(), self.cfg.train_params.grad_clipping
                    ).item()
                else:
                    grad_norm = check_grad_norm(self.pretext_model)
                self.adjust_learning_rate()
                self.opt_step += 1
            # skipped by accelerate while accumulating
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        names = ("repr_loss", "std_loss", "cov_loss")
        terms = {f"{n}_vision": t.item() for n, t in zip(names, terms_v)}
        terms.update({f"{n}_action": t.item() for n, t in zip(names, terms_a)})
        out = {k: v.detach() for k, v in out.items()}
        return loss.detach().item(), terms, grad_norm, out

    @timeit
    def forward_batch_dt(self, data):
        """Forward pass of a batch"""
        self.model.train()
        model = self.accelerator.unwrap_model(self.model)
        if self.cfg.finetune:
            # the frozen encoder must not update its BatchNorm statistics either
            model.image_encoder.eval()
        ## select only the last obs_len frames
        past_frames = [x.to(self.device, memory_format=torch.channels_last) for x in data["past_frames"]][
            -self.cfg.model.obs_len :
        ]
        goal_direction = data["goal_direction"].to(device=self.device)
        dt_gt = data["dt"].to(device=self.device)
        future_actions = self.get_future_actions(data)

        action, dt = self.model(past_frames, goal_direction)

        loss = self.criterion_dt(future_actions, action, dt_gt, dt)
        self.optimizer_dt.zero_grad(set_to_none=True)
        loss.backward()
        # gradient clipping
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.cfg.train_params.grad_clipping > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(params, self.cfg.train_params.grad_clipping).item()
        else:
            grad_norm = check_grad_norm(self.model)
        # update
        self.optimizer_dt.step()

        return loss.detach().item(), grad_norm

    @timeit
    @torch.no_grad()
    def validate(self):
        self.model.eval()

        errors3s, errors5s = [], []
        bar = tqdm(
            self.val_data,
            desc=f"Epoch {self.epoch:03}/{self.cfg.train_params.epochs:03}, validating",
            disable=not self.is_main,
        )
        for data in bar:
            # move data to device
            past_frames = [x.to(self.device, memory_format=torch.channels_last) for x in data["past_frames"]][
                -self.cfg.model.obs_len :
            ]
            goal_direction = data["goal_direction"].to(self.device)
            future_actions = self.get_future_actions(data)
            # forward
            pred_actions, _ = self.model(past_frames, goal_direction)
            pred_actions = pred_actions.float()
            # check loss in 5 seconds, and only 3 seconds (per sample, gathered across processes)
            error5s = (pred_actions - future_actions).pow(2).mean(dim=(1, 2))
            error3s = (pred_actions[:, :12] - future_actions[:, :12]).pow(2).mean(dim=(1, 2))
            errors5s.append(self.accelerator.gather_for_metrics(error5s))
            errors3s.append(self.accelerator.gather_for_metrics(error3s))
            bar.set_postfix(loss3s=error3s.mean().item(), loss5s=error5s.mean().item())
        bar.close()

        # average loss
        loss3s = torch.cat(errors3s).mean().item()
        loss5s = torch.cat(errors5s).mean().item()

        return loss3s, loss5s

    @torch.no_grad()
    def embed_validation_subset(self, pretext_model) -> dict:
        """Embeddings of the fixed validation subset, with the future trajectory and heading change of each sample"""
        outputs = {k: [] for k in ("img_embed", "ctx", "img_z", "future_positions", "heading")}
        for data in self.embedding_loader:
            past_frames = [x.to(self.device, memory_format=torch.channels_last) for x in data["past_frames"]]
            future_frame = data["future_frame"].to(device=self.device, memory_format=torch.channels_last)
            actions = self.normalize_actions(self.get_future_actions(data))
            with self.accelerator.autocast():
                out = pretext_model(past_frames, future_frame, actions)
            for name in ("img_embed", "ctx", "img_z"):
                outputs[name].append(out[name].float().cpu())
            outputs["future_positions"].append(data["future_positions"].float())
            outputs["heading"].append(data["future_yaw"][:, -1].float())
        return {k: torch.cat(v) for k, v in outputs.items()}

    def visualize(self, train_data, record: dict):
        """Visualizations on fixed validation samples, so the same images can be compared between epochs.
        """
        pretext_model = self.accelerator.unwrap_model(self.pretext_model)
        pretext_model.eval()
        epoch_dir = self.viz_dir / f"epoch_{self.epoch:03}"
        history_dir = self.viz_dir / "history"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        history_dir.mkdir(parents=True, exist_ok=True)
        data = self.viz_batch
        images = data["original_frame"].numpy()
        gt = data["future_positions"].numpy()
        metrics = {}

        # Grad-CAM w.r.t. the vision-action agreement on the fixed samples
        past_frames = [x.to(self.device) for x in data["past_frames"]]
        actions = self.normalize_actions(self.get_future_actions(data))
        cams = pretext_model.gradcam(past_frames, actions).cpu()
        previous = self.viz_state["cams"][-1][1] if self.viz_state["cams"] else None
        metrics.update(viz.cam_stats(cams, previous))
        self.viz_state["cams"].append((self.epoch, cams))

        # predictions of the downstream probe on the same samples, when it was trained this epoch
        preds = None
        if "val_loss5s" in record and self.cfg.model.action_type == "xy":
            model = self.accelerator.unwrap_model(self.model)
            model.eval()
            with torch.no_grad():
                preds, _ = model(past_frames[-self.cfg.model.obs_len :], data["goal_direction"].to(self.device))
            preds = preds[..., :2].float().cpu().numpy()
            self.viz_state["preds"].append((self.epoch, preds))

        # collapse and trajectory-information metrics on a larger fixed validation subset
        embeddings = self.embed_validation_subset(pretext_model)
        pretext_model.train()
        spectra = {}
        for name in ("img_embed", "ctx", "img_z"):
            metrics.update({f"val_{k}_{name}": v for k, v in collapse_metrics(embeddings[name]).items()})
            spectra[name] = viz.embedding_spectrum(embeddings[name])
        for name in ("img_embed", "ctx"):
            metrics[f"knn_traj_r2_{name}"] = viz.knn_trajectory_r2(
                embeddings[name], embeddings["future_positions"], self.cfg.train_params.knn_k
            )
        self.viz_state["spectra"].append((self.epoch, spectra))
        record.update(metrics)
        self.logger.log_metrics(metrics, epoch=self.epoch, step=self.iteration)

        size = images.shape[1:3]
        figures = {
            "samples": (viz.samples_figure(images, viz.upsample(cams, size), gt, preds, self.epoch),
                        epoch_dir / "samples.png"),
            "embedding_pca": (viz.pca_figure(embeddings["ctx"], embeddings["future_positions"][:, -1, 1].numpy(),
                                             embeddings["heading"].numpy(), self.epoch), epoch_dir / "pca_ctx.png"),
            "embedding_spectrum": (viz.spectrum_figure(self.viz_state["spectra"]), self.viz_dir / "spectrum.png"),
        }
        for i in range(len(images)):
            sample_cams = [(e, viz.upsample(c[i : i + 1], size)[0]) for e, c in self.viz_state["cams"]]
            sample_preds = [(e, p[i]) for e, p in self.viz_state["preds"]]
            figures[f"history_S{i:03}"] = (
                viz.history_figure(images[i], sample_cams, gt[i], sample_preds, i,
                                   self.cfg.train_params.visualize_history),
                history_dir / f"sample_{i:03}.png",
            )
        for name, (fig, path) in figures.items():
            fig.savefig(path, dpi=110)
            self.logger.log_figure(figure_name=name, figure=fig, step=self.iteration)
            plt.close(fig)

        # one augmented training clip (history + future frame), to check the augmentations
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        clip = [img[0].cpu() for img in train_data["past_frames"]] + [train_data["future_frame"][0].cpu()]
        clip = make_grid([(img * std + mean).clamp(0, 1) for img in clip])
        save_image(clip, epoch_dir / "train_clip.png")
        self.logger.log_image(clip, name="train_clip", step=self.iteration, image_channels="first")

    def write_history(self):
        """Per-epoch metrics as json, and the training curves as a figure"""
        directory = Path(self.cfg.directory.save)
        with (directory / "metrics_history.json").open("w") as f:
            json.dump(self.history, f, indent=2)
        fig = viz.curves_figure(self.history)
        fig.savefig(self.viz_dir / "curves.png", dpi=110)
        if self.epoch % self.cfg.train_params.visualize_every == 0:
            self.logger.log_figure(figure_name="training_curves", figure=fig, step=self.iteration)
        plt.close(fig)

    def init_dataloader(self):
        """Initializes the dataloaders"""
        self.accelerator.print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} - INITIALIZING the train and val dataloaders!"
        )
        # the main process builds the datasets first (and writes any missing trajectory cache); the other processes
        # then read the finished cache instead of racing to write it, and stay quiet
        with self.accelerator.main_process_first():
            dataset = SocialNavDataset(**self.cfg.dataset, verbose=self.is_main)
            val_dataset = SocialNavDataset(**self.cfg.val_dataset, verbose=self.is_main)
        # statistics to standardize the action encoder input
        stats = dataset.action_stats()[self.cfg.model.action_type]
        self.action_mean = torch.as_tensor(stats[0], device=self.device)
        self.action_std = torch.as_tensor(stats[1], device=self.device)
        weights = None
        if self.cfg.sampler.balance_power > 0:
            weights = dataset.sample_weights(**self.cfg.sampler)
        # fixed validation samples for visualization, spread over the whole set
        viz_idx = np.linspace(0, len(val_dataset) - 1, self.cfg.train_params.visualize_samples).astype(int)
        # only the main process visualizes
        self.viz_batch = default_collate([val_dataset[i] for i in viz_idx]) if self.is_main else None
        n_embed = min(self.cfg.train_params.embedding_samples, len(val_dataset))
        embed_idx = np.linspace(0, len(val_dataset) - 1, n_embed).astype(int).tolist()
        self.embedding_loader = DataLoader(
            Subset(val_dataset, embed_idx),
            batch_size=self.cfg.dataloader.batch_size,
            num_workers=self.cfg.dataloader.num_workers,
        )
        # creating dataset interface and dataloader for val data
        if self.cfg.train_params.debug:
            n = self.cfg.dataloader.batch_size * 2
            dataset = Subset(dataset, list(range(min(n, len(dataset)))))
            val_dataset = Subset(val_dataset, list(range(min(n, len(val_dataset)))))
            if weights is not None:
                weights = weights[: len(dataset)]

        loader_cfg = OmegaConf.to_container(self.cfg.dataloader)
        shuffle = loader_cfg.pop("shuffle")
        if weights is not None:
            generator = torch.Generator().manual_seed(self.cfg.train_params.seed)
            sampler = WeightedRandomSampler(weights, len(dataset), replacement=True, generator=generator)
            data = DataLoader(dataset, sampler=sampler, drop_last=True, **loader_cfg)
        else:
            # drop_last: a tiny last batch breaks the batch statistics of VICReg/Barlow and BatchNorm
            data = DataLoader(dataset, shuffle=shuffle, drop_last=True, **loader_cfg)
        val_data = DataLoader(val_dataset, shuffle=False, **loader_cfg)

        # log dataset status
        self.logger.log_parameters(
            {"train_len": len(dataset), "val_len": len(val_dataset)}
        )
        self.accelerator.print(
            f"Training consists of {len(dataset)} samples, and validation consists of {len(val_dataset)} samples."
        )

        return data, val_data

    def if_resume(self):
        if self.cfg.logger.resume:
            # load checkpoint
            self.accelerator.print(f"{datetime.now():%Y-%m-%d %H:%M:%S} - LOADING checkpoint!!!")
            save_dir = self.cfg.directory.load
            checkpoint = load_checkpoint(save_dir, self.device)
            self.accelerator.unwrap_model(self.pretext_model).load_state_dict(checkpoint["pretext_model"])
            self.accelerator.unwrap_model(self.model).load_state_dict(checkpoint["e2e_model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.optimizer_dt.load_state_dict(checkpoint["optimizer_dt"])
            self.epoch = checkpoint["epoch"] + 1
            self.e_loss = checkpoint["e_loss"]
            self.e_loss_dt = checkpoint["e_loss_dt"]
            self.iteration = checkpoint["iteration"] + 1
            self.opt_step = checkpoint["opt_step"]
            self.best = checkpoint["best"]
            self.history = checkpoint.get("history", [])
            self.viz_state = checkpoint.get("viz_state", {"cams": [], "preds": [], "spectra": []})
            self.checkpoint_log = checkpoint.get("checkpoint_log", [])
            self.accelerator.print(
                f"{datetime.now():%Y-%m-%d %H:%M:%S} "
                + f"LOADING checkpoint was successful, start from epoch {self.epoch}"
                + f" and loss {self.best}"
            )
        else:
            self.epoch = 1
            self.iteration = 0
            self.opt_step = 0
            self.best = np.inf
            self.e_loss = []
            self.e_loss_dt = []
            self.history = []  # one record of metrics per epoch
            self.viz_state = {"cams": [], "preds": [], "spectra": []}
            self.checkpoint_log = []  # metrics of every saved checkpoint

        self.logger.set_epoch(self.epoch)

    def init_logger(self, cfg):
        self.accelerator.print(f"{datetime.now():%Y-%m-%d %H:%M:%S} - INITIALIZING the logger!")
        logger = None
        # only the main process logs
        disabled = cfg.disabled or not self.is_main
        # Check to see if there is a key in environment:
        EXPERIMENT_KEY = cfg.experiment_key

        # First, let's see if we continue or start fresh:
        CONTINUE_RUN = cfg.resume
        if EXPERIMENT_KEY and CONTINUE_RUN:
            # There is one, but the experiment might not exist yet:
            api = comet_ml.API()  # Assumes API key is set in config/env
            try:
                api_experiment = api.get_experiment_by_id(EXPERIMENT_KEY)
            except Exception:
                api_experiment = None
            if api_experiment is not None:
                CONTINUE_RUN = True
                # We can get the last details logged here, if logged:
                # step = int(api_experiment.get_parameters_summary("batch")["valueCurrent"])
                # epoch = int(api_experiment.get_parameters_summary("epochs")["valueCurrent"])

        if CONTINUE_RUN:
            # 1. Recreate the state of ML system before creating experiment
            # otherwise it could try to log params, graph, etc. again
            # ...
            # 2. Setup the existing experiment to carry on:
            logger = comet_ml.ExistingExperiment(
                previous_experiment=EXPERIMENT_KEY,
                disabled=disabled,
                log_env_details=self.cfg.logger.log_env_details,  # to continue env logging
                log_env_gpu=True,  # to continue GPU logging
                log_env_cpu=True,  # to continue CPU logging
                auto_histogram_weight_logging=True,
                auto_histogram_gradient_logging=True,
                auto_histogram_activation_logging=True,
            )
            # Retrieved from above APIExperiment
            # self.logger.set_epoch(epoch)

        else:
            if cfg.online:
                logger = comet_ml.Experiment(
                    disabled=disabled,
                    project_name=cfg.project,
                    log_env_details=self.cfg.logger.log_env_details,
                    log_env_gpu=True,  # to continue GPU logging
                    log_env_cpu=True,  # to continue CPU logging
                    auto_histogram_weight_logging=True,
                    auto_histogram_gradient_logging=True,
                    auto_histogram_activation_logging=True,
                )
                logger.set_name(cfg.experiment_name)
                logger.add_tags(cfg.tags.split())
                logger.log_parameters(OmegaConf.to_container(self.cfg, resolve=True))
            else:
                logger = comet_ml.OfflineExperiment(
                    disabled=disabled,
                    project_name=cfg.project,
                    offline_directory=cfg.offline_directory,
                    auto_histogram_weight_logging=True,
                    log_env_details=self.cfg.logger.log_env_details,
                    log_env_gpu=True,  # to continue GPU logging
                    log_env_cpu=True,  # to continue CPU logging
                )
                logger.set_name(cfg.experiment_name)
                logger.add_tags(cfg.tags.split())
                logger.log_parameters(OmegaConf.to_container(self.cfg, resolve=True))

        return logger

    def save(self, name=None, is_best: bool = False, record: dict = None):
        self.accelerator.wait_for_everyone()
        if not self.is_main:
            return
        model = self.accelerator.unwrap_model(self.pretext_model)

        checkpoint = {
            "time": str(datetime.now()),
            "epoch": self.epoch,
            "iteration": self.iteration,
            "opt_step": self.opt_step,
            "visual_encoder": model.img_backbone.state_dict(),
            "action_encoder": model.action_backbone.state_dict(),
            "transformer_encoder": model.transformer_encoder.state_dict(),
            "img_compressor": model.image_compressor.state_dict(),
            "action_compressor": model.action_compressor.state_dict(),
            "pretext_model": model.state_dict(),
            "model_name": type(model).__name__,
            "optimizer": self.optimizer.state_dict(),
            "optimizer_dt": self.optimizer_dt.state_dict(),
            "optimizer_name": type(self.optimizer).__name__,
            "best": self.best,
            "e_loss": self.e_loss,
            "e_loss_dt": self.e_loss_dt,
            "e2e_model": self.accelerator.unwrap_model(self.model).state_dict(),
            "history": self.history,
            "viz_state": self.viz_state,
            "checkpoint_log": self.checkpoint_log,
            # everything needed to run the model without the training setup (see run_policy_video.py)
            "config": OmegaConf.to_container(self.raw_cfg, resolve=True),
            "action_stats": {"mean": self.action_mean.cpu(), "std": self.action_std.cpu()},
        }

        if name is None:
            save_name = f"{self.cfg.directory.model_name}-E{self.epoch}"
        else:
            save_name = name

        # log first, so the checkpoint also contains its own entry (used when resuming)
        self.log_checkpoint(save_name, is_best, record or {})
        save_checkpoint(checkpoint, is_best, self.cfg.directory.save, save_name)
        if self.cfg.logger.upload_model:
            # upload only the current checkpoint
            log_model(self.logger, checkpoint, model_name=save_name)

    def log_checkpoint(self, save_name: str, is_best: bool, record: dict):
        entry = {
            "file": f"{save_name}.pth",
            "best_copy": f"{save_name}-best.pth" if is_best else None,
            "best_when_saved": is_best,  # best so far at the time of saving; the overall best is under "best"
            "saved_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            **{k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in record.items()},
        }
        self.checkpoint_log.append(entry)
        best = min(
            (c for c in self.checkpoint_log if c.get("val_loss5s") is not None),
            key=lambda c: c["val_loss5s"],
            default=None,
        )
        directory = Path(self.cfg.directory.save)
        with (directory / "checkpoints.json").open("w") as f:
            json.dump({"best": best, "checkpoints": self.checkpoint_log}, f, indent=2)
        columns = ("epoch", "train_loss", "train_lossDT", "val_loss3s", "val_loss5s", "val_rank_ctx",
                   "knn_traj_r2_ctx", "cam_top_fraction")
        rows = [f"{'file':<60} {'best':<5} " + " ".join(f"{c:>16}" for c in columns)]
        for c in self.checkpoint_log:
            values = " ".join(
                f"{c[k]:>16.4f}" if isinstance(c.get(k), float) else f"{str(c.get(k, '-')):>16}" for k in columns
            )
            rows.append(f"{c['file']:<60} {'*' if c is best else '':<5} {values}")
        (directory / "checkpoints.txt").write_text("\n".join(rows) + "\n")

    def init_model(self, cfg):
        """Initializes the model"""
        self.accelerator.print(f"{datetime.now():%Y-%m-%d %H:%M:%S} - INITIALIZING the model!")
        model, pretext_model = build_models(self.cfg, self.device, log=self.accelerator.print)
        if self.accelerator.num_processes > 1 and self.cfg.train_params.sync_bn:
            pretext_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(pretext_model)
        return model, pretext_model

    @torch.no_grad()
    def update_weights(self):
        """Copies the pretext weights into the downstream probe"""
        src = self.accelerator.unwrap_model(self.pretext_model)
        dst = self.accelerator.unwrap_model(self.model)
        dst.image_encoder.load_state_dict(src.img_backbone.state_dict())
        dst.image_compressor.load_state_dict(src.image_compressor.state_dict())
        if isinstance(dst.controller, TransformerPolicy):
            dst.controller.ctx_token_emb.copy_(src.ctx_token_emb)
            # copy the weights of the transformer as well, but don't freeze the weights
            dst.controller.transformer_encoder.load_state_dict(src.transformer_encoder.state_dict())
            dst.controller.ln.load_state_dict(src.ln.state_dict())
            # the ctx token and the frames share positions; the policy then has the goal token before the registers
            n = 1 + self.cfg.model.obs_len
            dst.controller.pos_encoder.positional_encoding[:, :n].copy_(
                src.positional_encoding.positional_encoding[:, :n]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", default="conf/config", type=str)
    args = parser.parse_args()
    cfg_path = args.conf
    learner = Learner(cfg_path)
    learner.train()
