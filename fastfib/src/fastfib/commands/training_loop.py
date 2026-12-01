from __future__ import annotations

import gc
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
from fastfib.progress import ProgressReporter
from fastfib.models.utils import sync_object_from_rank, sync_step_from_rank
from fastfib.optim.optim import adjust_learning_rate
from fastfib.run.megacache import (
    initialize_task_megacache,
    maybe_load_task_megacache,
    save_task_megacache,
)
from fastfib.utils.utils import setup_run


class TrainingLoopBase:
    """Shared step-based training engine for base, deblur, and fine-tune stages."""

    section_name = "train"
    stage_label = "train"
    megacache_mode = "train"
    checkpoint_sync_fields: tuple[str, ...] = ()
    # Whether the training loader keeps its workers between epochs (fine-tune stages release them).
    persistent_workers = True

    def log(self, message):
        return logger_info(message, self.rank)

    def _to_device_tensor(self, tensor, *, dtype=None):
        tensor = tensor.to(
            device=self.device,
            dtype=dtype,
            non_blocking=True,
        )
        return self._apply_input_memory_format(tensor)

    def _apply_input_memory_format(self, tensor):
        if self.input_memory_format is not None and tensor.ndim == (self.model_ndim + 2):
            tensor = tensor.contiguous(memory_format=self.input_memory_format)
        return tensor

    def _photometric_loss(self, pred, target, mask=None):
        if mask is None:
            return self.loss_fn(pred, target)
        return self.loss_fn.forward_masked(pred, target, mask)

    def init_session_common(self, *, resume_section: str | None = None):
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
                resume_section=resume_section or self.section_name,
                # What this stage reads: its data and the checkpoints it starts from.
                inputs=[
                    OmegaConf.select(self.train_cfg, name, default=None)
                    for name in ("dataset_dir", "init_ckpt", "base_ckpt", "init_deblur_ckpt")
                ],
            )
            set_logger(self.train_cfg.train_dir)
            self.dashboard = init_dashboard(self.cfg, section_name=self.section_name)

        self.train_cfg.load_ckpt = sync_object_from_rank(
            self.train_cfg.load_ckpt,
            src=0,
        )
        for field_name in self.checkpoint_sync_fields:
            setattr(
                self.train_cfg,
                field_name,
                sync_object_from_rank(getattr(self.train_cfg, field_name), src=0),
            )

        self.log(f"# of processes = {self.world_size}")
        sync_nodes(self.world_size, self.device)

    def init_dataloader_common(self):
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
        """What the compiled model is built from, for the Mega-Cache key."""
        return {"network": self.network}

    def init_megacache(self, mode: str | None = None):
        initialize_task_megacache(
            self,
            cfg=self.cfg,
            section=self.train_cfg,
            run_dir=self.train_cfg.train_dir,
            mode=self.megacache_mode if mode is None else mode,
            model=self.megacache_model(),
        )

    def maybe_load_megacache(self, input_tensor):
        maybe_load_task_megacache(
            self,
            input_tensor,
            mixed_precision=self.train_cfg.mixed_precision,
        )

    def save_megacache(self):
        save_task_megacache(self)

    def resolve_load_ckpt_path(self):
        return resolve_load_ckpt_path(self.train_cfg.load_ckpt)

    def print_train_loss(self, train_loss, grad_norm, print_time):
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
        return {key: 0 for key in train_loss.keys()}, 0.0

    def _stop_on_bad_event(self):
        """Every rank sees the same reduced window, so all of them stop here together."""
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
        """Release task-owned workers and accelerator resources."""

        self.close_dashboard()

        device = getattr(self, "device", None)
        uses_cuda = isinstance(device, int)
        if isinstance(device, torch.device):
            uses_cuda = device.type == "cuda"
        elif isinstance(device, str):
            uses_cuda = device.startswith("cuda")
        if uses_cuda and torch.cuda.is_available():
            torch.cuda.synchronize(device=device)

        for attribute in (
            "train_loader",
            "val_loader",
            "dashboard",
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

    def after_validation(self) -> None:
        self.enter_train_mode()

    def training_parameters(self):
        return self.model.parameters()

    def compute_training_loss(self, data, *, current_step: int):
        raise NotImplementedError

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
                # Never overwrite last.pt with corrupted weights when a non-finite step occurred between prints.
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
