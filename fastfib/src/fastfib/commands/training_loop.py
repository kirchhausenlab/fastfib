from __future__ import annotations

import gc
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from fastfib.commands.train_utils import (
    NonFiniteTrainingError,
    build_dashboard_payload,
    deferred_bad_event_message,
    new_train_window,
    reduce_train_window,
    resolve_load_ckpt_path,
    update_train_window,
)
from fastfib.data.dataset import get_dataloader
from fastfib.ddp.utils import (
    cleanup,
    set_DDP,
    set_global_seed,
    set_torch_backends,
    sync_nodes,
)
from fastfib.logging.logging import finish_dashboard, init_dashboard, logger_info, set_logger
from fastfib.loss import PhotometricLoss
from fastfib.models.models import get_input_memory_format
from fastfib.models.utils import (
    copy_checkpoint,
    is_cuda_device,
    sync_object_from_rank,
    sync_step_from_rank,
    to_device_tensor,
)
from fastfib.optim.optim import adjust_learning_rate, get_optimizer
from fastfib.optim.scaler import NativeScaler
from fastfib.progress import ProgressReporter
from fastfib.run.megacache import TaskMegaCache
from fastfib.utils.utils import get_model_ndim, setup_run


class TrainingLoopBase:
    section_name = "train"
    stage_label = "train"
    megacache_mode = "train"
    val_summary_key = "base"
    checkpoint_sync_fields: tuple[str, ...] = ()
    persistent_workers = True

    def __init__(self, cfg, *, ddp_state=None, manage_process_group=True):
        self.cfg = cfg
        self.train_cfg = OmegaConf.select(self.cfg, self.section_name)
        if self.train_cfg is None:
            raise ValueError(f"{self.section_name} section is required.")
        self.ddp_state = ddp_state
        self.manage_process_group = bool(manage_process_group)
        self.model_ndim = get_model_ndim(self.cfg)
        self.input_memory_format = get_input_memory_format(
            self.model_ndim,
            channels_last_3d=self.train_cfg.channels_last_3d,
        )
        self.compute_dtype = torch.float16 if self.train_cfg.mixed_precision else torch.float32
        self.last_val_loss = None
        self.print_freq = int(self.train_cfg.print_freq)
        self.clip_grad = float(self.train_cfg.clip_grad)

        self.init_session()
        self.init_model()
        self.init_megacache()
        self.init_dataloader()

    def log(self, message):
        return logger_info(message, self.rank)

    def _to_device_tensor(self, tensor, *, dtype=None):
        return to_device_tensor(
            tensor,
            device=self.device,
            dtype=dtype,
            memory_format=self.input_memory_format,
            model_ndim=self.model_ndim,
        )

    def _unpack_batch(self, data):
        return (
            self._to_device_tensor(data["collated_input"], dtype=self.compute_dtype),
            self._to_device_tensor(data["collated_target"], dtype=self.compute_dtype),
            self._to_device_tensor(data["collated_input_stats"], dtype=torch.float32),
            self._to_device_tensor(data["collated_mask"]),
        )

    def _photometric_loss(self, pred, target, mask=None):
        if mask is None:
            return self.loss_fn(pred, target)
        return self.loss_fn.forward_masked(pred, target, mask)

    def _init_training_tools(self, model) -> None:
        self.optimizer = get_optimizer(model, self.train_cfg)
        self.scaler = NativeScaler(self.train_cfg.mixed_precision)
        self.loss_fn = PhotometricLoss()
        if self.train_cfg.optim.optim == "adamw":
            fused = bool(self.optimizer.defaults.get("fused", False))
            capturable = bool(self.optimizer.defaults.get("capturable", False))
            self.log(f"AdamW settings: fused={fused}, capturable={capturable}")

    def init_session(self):
        if not hasattr(self, "train_cfg"):
            self.train_cfg = OmegaConf.select(self.cfg, self.section_name)
        set_torch_backends()
        if self.ddp_state is None:
            self.world_size, self.rank, self.device = set_DDP()
        else:
            self.world_size, self.rank, self.device = self.ddp_state
            if self.world_size > 1 and (not dist.is_available() or not dist.is_initialized()):
                raise RuntimeError("External ddp_state provided but distributed process group is not initialized.")

        set_global_seed(self.cfg.seed, self.rank)

        if self.rank == 0:
            setup_run(
                self.train_cfg.train_dir,
                self.cfg,
                non_interactive=self.cfg.non_interactive,
                resume_section=self.section_name,
                inputs=[
                    OmegaConf.select(self.train_cfg, name, default=None)
                    for name in ("dataset_dir", "init_ckpt", "base_ckpt", "init_deblur_ckpt")
                ],
            )
            set_logger(self.train_cfg.train_dir)
            self.dashboard = init_dashboard(self.cfg, section_name=self.section_name)

        self.train_cfg.load_ckpt = sync_object_from_rank(self.train_cfg.load_ckpt, src=0)
        for field_name in self.checkpoint_sync_fields:
            setattr(
                self.train_cfg,
                field_name,
                sync_object_from_rank(getattr(self.train_cfg, field_name), src=0),
            )

        self.log(f"# of processes = {self.world_size}")
        sync_nodes(self.world_size, self.device)

    def init_model(self):
        raise NotImplementedError

    def init_dataloader(self):
        self.enable_validation = self.train_cfg.enable_validation
        self.val_freq = self.train_cfg.val_freq
        self.train_loader = get_dataloader(
            self.cfg,
            split="train",
            train_section=self.train_cfg,
            persistent_workers=self.persistent_workers,
        )
        self.val_loader = None
        if self.enable_validation:
            self.val_loader = get_dataloader(
                self.cfg,
                split="val",
                train_section=self.train_cfg,
            )

    def megacache_model(self) -> dict:
        return {"network": self.network}

    def init_megacache(self, mode: str | None = None):
        self.megacache = TaskMegaCache(
            cfg=self.cfg,
            section=self.train_cfg,
            run_dir=self.train_cfg.train_dir,
            mode=self.megacache_mode if mode is None else mode,
            model=self.megacache_model(),
            device=self.device,
            rank=self.rank,
            world_size=self.world_size,
            log=self.log,
        )

    def maybe_load_megacache(self, input_tensor):
        self.megacache.maybe_load(input_tensor, mixed_precision=self.train_cfg.mixed_precision)

    def save_megacache(self):
        self.megacache.save()

    def resolve_load_ckpt_path(self):
        return resolve_load_ckpt_path(self.train_cfg.load_ckpt)

    def _write_checkpoint(self, save_ckpt_path: Path, save_step: int) -> bool:
        raise NotImplementedError

    def save_model(self, step=None):
        save_step = int(self.step if step is None else step)
        zfill = len(str(self.train_cfg.optim.total_steps))
        save_ckpt_path = Path(self.train_cfg.train_dir) / (str(save_step).zfill(zfill) + ".pt")
        if self._write_checkpoint(save_ckpt_path, save_step):
            copy_checkpoint(save_ckpt_path, Path(self.train_cfg.train_dir) / "last.pt")

    def print_train_loss(self, train_loss, grad_norm, print_time) -> None:
        self.dashboard.log(
            build_dashboard_payload(self.optimizer, train_loss, grad_norm=grad_norm),
            step=self.step,
        )

        message = f"Step {self.step}/{self.train_cfg.optim.total_steps} :: train loss: "
        message += ", ".join(f"{value:.6f} ({key})" for key, value in train_loss.items())
        if grad_norm is not None:
            message += f", grad norm: {float(grad_norm):.6f}"
        message += f", E.T.: {(perf_counter() - print_time):.3f}s"
        self.log(message)

    def _stop_on_bad_event(self):
        message = deferred_bad_event_message(print_freq=self.print_freq)
        if self.rank == 0:
            self.log(message)
        self.close_dashboard()
        if self.manage_process_group:
            cleanup(self.world_size)
        raise NonFiniteTrainingError(message)

    def close_dashboard(self) -> None:
        if bool(getattr(self, "_dashboard_closed", False)):
            return
        dashboard = getattr(self, "dashboard", None)
        if dashboard is not None and self.rank == 0:
            finish_dashboard(dashboard)
        self._dashboard_closed = True

    def release_resources(self) -> None:
        self.close_dashboard()

        device = getattr(self, "device", None)
        uses_cuda = is_cuda_device(device)
        if uses_cuda and torch.cuda.is_available():
            torch.cuda.synchronize(device=device)

        for attribute in (
            "train_loader",
            "val_loader",
            "dashboard",
            "megacache",
            "optimizer",
            "scaler",
            "loss_fn",
            "model",
            "base_model",
            "deblur_model",
            "sigma_max",
        ):
            if hasattr(self, attribute):
                setattr(self, attribute, None)

        gc.collect()
        if uses_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_or_initialize_training_state(self) -> int:
        raise NotImplementedError

    def sync_training_state(self, step: int) -> int:
        return sync_step_from_rank(step, self.device, src=0)

    def enter_train_mode(self) -> None:
        self.model.train()

    def enter_eval_mode(self) -> None:
        self.model.eval()

    def after_validation(self) -> None:
        self.enter_train_mode()

    def training_parameters(self):
        return self.model.parameters()

    def validation_loss_keys(self) -> tuple[str, ...]:
        return (self.val_summary_key,)

    def compute_training_loss(self, data, *, current_step: int):
        raise NotImplementedError

    def compute_validation_loss(self, x, target, input_stats, mask, *, step: int) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def run_validation_step(self, step: int):
        if not self.enable_validation or self.val_loader is None:
            return None

        self.enter_eval_mode()
        val_loss_sums = {
            key: torch.zeros((), device=self.device, dtype=torch.float64) for key in self.validation_loss_keys()
        }
        sample_count = torch.zeros((), device=self.device, dtype=torch.float64)

        with torch.inference_mode():
            for data in self.val_loader:
                x, target, input_stats, mask = self._unpack_batch(data)
                loss_dict = self.compute_validation_loss(x, target, input_stats, mask, step=step)
                batch_size = float(x.shape[0])
                sample_count += batch_size
                for key, value in loss_dict.items():
                    if key not in val_loss_sums:
                        val_loss_sums[key] = torch.zeros((), device=self.device, dtype=torch.float64)
                    val_loss_sums[key] += value.detach().to(torch.float64) * batch_size

        if self.world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.all_reduce(sample_count, op=dist.ReduceOp.SUM)
            for value in val_loss_sums.values():
                dist.all_reduce(value, op=dist.ReduceOp.SUM)

        if float(sample_count.item()) <= 0:
            raise ValueError("Validation dataloader produced zero samples.")

        val_loss = {key: float((value / sample_count).item()) for key, value in val_loss_sums.items()}

        if self.rank == 0:
            message = f"Step {step} :: validation loss: "
            message += ", ".join(f"{value:.6f} ({key})" for key, value in val_loss.items())
            self.log(message)

            dashboard_payload = {f"val/{key}": value for key, value in val_loss.items()}
            dashboard_payload["val_loss"] = val_loss[self.val_summary_key]
            self.dashboard.log(dashboard_payload, step=self.step)

        self.last_val_loss = val_loss
        sync_nodes(self.world_size, self.device)
        return val_loss

    def run_training(self):
        self.step = int(self.load_or_initialize_training_state())
        self.step = self.sync_training_state(self.step)

        halt_steps = self.train_cfg.halt_steps
        if self.rank == 0 and halt_steps != int(self.train_cfg.optim.total_steps):
            self.log(
                f"Using {self.stage_label}.halt_steps={halt_steps} for early stop while "
                f"keeping optimizer schedule on {self.stage_label}.optim.total_steps="
                f"{int(self.train_cfg.optim.total_steps)}."
            )

        print_time = perf_counter()
        progress = ProgressReporter() if self.rank == 0 else None
        self.enter_train_mode()
        train_window = new_train_window()
        last_saved_step = None

        if self.step >= halt_steps:
            sync_nodes(self.world_size, self.device)
            self.close_dashboard()
            if self.manage_process_group:
                cleanup(self.world_size)
            return

        saw_train_batches = False
        for data in self.train_loader:
            if self.step >= halt_steps:
                break

            current_step = int(self.step)
            saw_train_batches = True

            self.optimizer.zero_grad(set_to_none=True)
            loss, loss_dict, batch_size = self.compute_training_loss(
                data,
                current_step=current_step,
            )
            local_bad_event = bool((~torch.isfinite(loss.detach())).item())

            adjust_learning_rate(self.optimizer, current_step, self.train_cfg)
            grad_norm = self.scaler(
                loss,
                self.optimizer,
                clip_grad=self.clip_grad,
                parameters=self.training_parameters(),
            )
            self.save_megacache()

            grad_norm = grad_norm.detach()
            grad_norm_is_finite = bool(torch.isfinite(grad_norm).item())
            update_train_window(
                train_window,
                loss_dict=loss_dict,
                batch_size=batch_size,
                grad_norm=(grad_norm if grad_norm_is_finite else None),
                bad_event=local_bad_event,
            )
            self.step = current_step + 1
            if progress is not None:
                progress(f"{self.stage_label} step", self.step, halt_steps)

            if self.step % self.print_freq == 0:
                reduced_window = reduce_train_window(train_window, device=self.device, world_size=self.world_size)
                train_window = new_train_window()

                if reduced_window["bad_event"]:
                    self._stop_on_bad_event()

                if self.rank == 0:
                    self.print_train_loss(
                        reduced_window["loss_dict"],
                        reduced_window["grad_norm"],
                        print_time,
                    )
                    print_time = perf_counter()
                if self.step % self.train_cfg.save_freq == 0:
                    self.save_model(step=current_step)
                    last_saved_step = current_step
            elif self.step % self.train_cfg.save_freq == 0:
                if train_window["bad_event"] or self.world_size > 1:
                    bad_flag = torch.tensor(
                        1 if train_window["bad_event"] else 0,
                        device=self.device,
                        dtype=torch.int32,
                    )
                    if self.world_size > 1 and dist.is_available() and dist.is_initialized():
                        dist.all_reduce(bad_flag, op=dist.ReduceOp.MAX)
                    if int(bad_flag.item()) > 0:
                        self._stop_on_bad_event()
                self.save_model(step=current_step)
                last_saved_step = current_step

            if self.enable_validation and self.step % self.val_freq == 0:
                self.run_validation_step(self.step)
                self.after_validation()

        if not saw_train_batches:
            sync_nodes(self.world_size, self.device)
            self.close_dashboard()
            if self.manage_process_group:
                cleanup(self.world_size)
            raise ValueError("Training dataloader produced zero batches.")

        if train_window["loss_weight"] > 0.0:
            reduced_window = reduce_train_window(train_window, device=self.device, world_size=self.world_size)
            if reduced_window["bad_event"]:
                self._stop_on_bad_event()
            if self.rank == 0:
                self.print_train_loss(
                    reduced_window["loss_dict"],
                    reduced_window["grad_norm"],
                    print_time,
                )

        last_completed_step = int(self.step) - 1
        if last_completed_step >= 0 and last_saved_step != last_completed_step:
            self.save_model(step=last_completed_step)

        sync_nodes(self.world_size, self.device)
        self.close_dashboard()
        if self.manage_process_group:
            cleanup(self.world_size)
