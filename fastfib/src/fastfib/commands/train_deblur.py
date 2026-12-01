import torch
import torch.distributed as dist
from pathlib import Path
from omegaconf import OmegaConf

from fastfib.commands.training_loop import TrainingLoopBase
from fastfib.ddp.utils import sync_nodes
from fastfib.loss import (
    PhotometricLoss,
    sample_train_sigma as _sample_train_sigma,
)
from fastfib.models.models import get_base_model, get_deblur_model, get_input_memory_format
from fastfib.models.record import make_record, read_record, require_ndim, same_model
from fastfib.models.utils import (
    copy_checkpoint,
    count_model_params,
    load_ckpt,
    load_deblur_ckpt,
    map_location_for_device,
    save_deblur_ckpt,
    sync_model_across_ranks,
)
from fastfib.optim.optim import get_optimizer
from fastfib.optim.scaler import NativeScaler
from fastfib.utils.utils import (
    get_args,
    get_model_ndim,
    parse_config,
)


class TrainDeblur(TrainingLoopBase):
    section_name = "train_deblur"
    stage_label = "train_deblur"
    megacache_mode = "train_deblur"
    checkpoint_sync_fields = ("base_ckpt",)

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

        self.init_session()
        self.network, self.sigma_max_values = self.model_spec()
        self.sigma_max = torch.tensor(self.sigma_max_values, device=self.device, dtype=torch.float32)
        self.lambda_anchor = float(self.train_cfg.lambda_anchor)
        self.lambda_zero_consistency = float(self.train_cfg.lambda_zero_consistency)
        self.sigma_ramp_steps = int(self.train_cfg.sigma_ramp_steps)
        self.print_freq = int(self.train_cfg.print_freq)
        self.clip_grad = float(self.train_cfg.clip_grad)

        self.init_model()
        self.init_megacache()
        self.init_dataloader()

    def _sample_train_sigma(self, batch_size: int, *, step: int | None = None) -> torch.Tensor:
        sigma_step = self.step if step is None else step
        return _sample_train_sigma(
            batch_size=batch_size,
            model_ndim=self.model_ndim,
            sigma_max=self.sigma_max,
            step=sigma_step,
            ramp_steps=self.sigma_ramp_steps,
            device=self.device,
        )

    def _model_ops(self):
        model = self.deblur_model.module if hasattr(self.deblur_model, "module") else self.deblur_model
        return getattr(model, "_orig_mod", model)

    def init_session(self):
        self.init_session_common(resume_section=self.section_name)

    def model_spec(self) -> tuple[dict, list[float]]:
        """(network, sigma_max) of the deblur model this stage trains. Deblur training creates a deblur
        model: its network is that of the base checkpoint it builds on, and sigma_max is this stage's
        setting. A resumed run must be the model its checkpoint records."""
        base = read_record(self.train_cfg.base_ckpt)
        require_ndim(base, self.model_ndim, self.train_cfg.base_ckpt)
        sigma_max = list(self.train_cfg.sigma_max)
        resume = self.resolve_load_ckpt_path()
        if resume and not same_model(
            read_record(resume), make_record("deblur", self.model_ndim, base["network"], sigma_max)
        ):
            raise ValueError(f"The base checkpoint and sigma_max do not match the model recorded in {resume}.")
        return base["network"], sigma_max

    def megacache_model(self) -> dict:
        return {"network": self.network, "sigma_max": list(self.sigma_max_values)}

    def init_model(self):
        self.base_model = get_base_model(
            self.model_ndim,
            self.network,
            self.device,
            world_size=1,
            compile=self.train_cfg.compile,
            channels_last_3d=self.train_cfg.channels_last_3d,
        )
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()

        self.deblur_model = get_deblur_model(
            self.model_ndim,
            self.network,
            self.sigma_max_values,
            self.device,
            world_size=self.world_size,
            compile=self.train_cfg.compile,
            fourier_blur_pad_sigma=self.train_cfg.fourier_blur_pad_sigma,
            channels_last_3d=self.train_cfg.channels_last_3d,
        )
        self.optimizer = get_optimizer(self.deblur_model, self.train_cfg)
        self.scaler = NativeScaler(self.train_cfg.mixed_precision)
        self.loss_fn = PhotometricLoss()
        if self.train_cfg.optim.optim == "adamw":
            fused = bool(self.optimizer.defaults.get("fused", False))
            capturable = bool(self.optimizer.defaults.get("capturable", False))
            self.log(f"AdamW settings: fused={fused}, capturable={capturable}")

        self.log(f"# of frozen base parameters = {count_model_params(self.base_model)[0]}")
        self.log(f"# of trainable deblur parameters = {count_model_params(self.deblur_model)[1]}")

    def init_dataloader(self):
        self.init_dataloader_common()

    def save_model(self, step=None):
        save_step = int(self.step if step is None else step)
        zfill = len(str(self.train_cfg.optim.total_steps))
        save_ckpt_path = Path(self.train_cfg.train_dir) / (str(save_step).zfill(zfill) + ".pt")
        checkpoint_written = save_deblur_ckpt(
            save_ckpt_path,
            base_model=self.base_model,
            deblur_model=self.deblur_model,
            step=save_step,
            optimizer=self.optimizer,
            scaler=self.scaler,
            record=make_record("deblur", self.model_ndim, self.network, self.sigma_max_values),
        )
        if checkpoint_written:
            save_ckpt_last_path = Path(self.train_cfg.train_dir) / "last.pt"
            copy_checkpoint(save_ckpt_path, save_ckpt_last_path)

    def _forward_loss_terms(self, x, target, input_stats, mask, *, step: int):
        lambda_anchor = self.lambda_anchor
        lambda_zero_consistency = self.lambda_zero_consistency
        has_anchor_term = lambda_anchor > 0
        has_zero_term = lambda_zero_consistency > 0
        sigma = self._sample_train_sigma(x.shape[0], step=step)
        deblur_ops = self._model_ops()

        with torch.no_grad(), torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
            y0, guides = self.base_model(
                x,
                input_stats=input_stats,
                return_features=True,
            )
            y0 = y0.detach()
            guides = [guide.detach() for guide in guides]

        with torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
            y_deblur = self.deblur_model(
                guides,
                sigma=sigma,
                input_stats=input_stats,
            )
            y_deblur_blur = deblur_ops.apply_blur_kernel(y_deblur, sigma=sigma)
            objective_terms = {
                "n2n": self._photometric_loss(y_deblur_blur, target, mask),
            }
            if has_anchor_term:
                objective_terms["anchor"] = lambda_anchor * self._photometric_loss(
                    y_deblur_blur,
                    y0,
                    mask,
                )
            if has_zero_term:
                y_deblur_zero = self.deblur_model(
                    guides,
                    sigma=torch.zeros_like(sigma),
                    input_stats=input_stats,
                )
                objective_terms["zero"] = lambda_zero_consistency * self._photometric_loss(
                    y_deblur_zero,
                    y0,
                    mask,
                )
            loss = sum(objective_terms.values())
            loss_dict = dict(objective_terms)
            loss_dict["total"] = loss
        return loss, loss_dict

    def run_validation_step(self, step: int):
        if not self.enable_validation or self.val_loader is None:
            return None

        self.base_model.eval()
        self.deblur_model.eval()

        val_loss_sums = {
            "n2n": torch.zeros((), device=self.device, dtype=torch.float64),
        }
        if self.lambda_anchor > 0:
            val_loss_sums["anchor"] = torch.zeros((), device=self.device, dtype=torch.float64)
        if self.lambda_zero_consistency > 0:
            val_loss_sums["zero"] = torch.zeros((), device=self.device, dtype=torch.float64)
        val_loss_sums["total"] = torch.zeros((), device=self.device, dtype=torch.float64)
        sample_count = torch.zeros((), device=self.device, dtype=torch.float64)

        with torch.inference_mode():
            for data in self.val_loader:
                x = self._to_device_tensor(
                    data["collated_input"],
                    dtype=self.compute_dtype,
                )
                target = self._to_device_tensor(
                    data["collated_target"],
                    dtype=self.compute_dtype,
                )
                input_stats = self._to_device_tensor(
                    data["collated_input_stats"],
                    dtype=torch.float32,
                )
                mask = self._to_device_tensor(data["collated_mask"])

                _loss, loss_dict = self._forward_loss_terms(
                    x,
                    target,
                    input_stats,
                    mask,
                    step=step,
                )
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
            dashboard_payload["val_loss"] = val_loss["total"]
            self.dashboard.log(dashboard_payload, step=self.step)

        self.last_val_loss = val_loss
        sync_nodes(self.world_size, self.device)
        return val_loss

    def load_or_initialize_training_state(self) -> int:
        load_ckpt_path = self.resolve_load_ckpt_path()
        if load_ckpt_path:
            return load_deblur_ckpt(
                load_ckpt_path,
                base_model=self.base_model,
                deblur_model=self.deblur_model,
                optimizer=self.optimizer,
                scaler=self.scaler,
                map_location=map_location_for_device(self.device),
            )
        load_ckpt(
            self.train_cfg.base_ckpt,
            self.base_model,
            map_location=map_location_for_device(self.device),
        )
        return 0

    def sync_training_state(self, step: int) -> int:
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()

        step = super().sync_training_state(step)
        sync_model_across_ranks(self.base_model, src=0)
        sync_model_across_ranks(self.deblur_model, src=0)
        return step

    def training_parameters(self):
        return self.deblur_model.parameters()

    def enter_train_mode(self) -> None:
        self.deblur_model.train()
        self.base_model.eval()

    def after_validation(self) -> None:
        self.enter_train_mode()

    def compute_training_loss(self, data, *, current_step: int):
        x = self._to_device_tensor(
            data["collated_input"],
            dtype=self.compute_dtype,
        )
        target = self._to_device_tensor(
            data["collated_target"],
            dtype=self.compute_dtype,
        )
        input_stats = self._to_device_tensor(
            data["collated_input_stats"],
            dtype=torch.float32,
        )
        mask = self._to_device_tensor(data["collated_mask"])

        self.maybe_load_megacache(x)
        loss, loss_dict = self._forward_loss_terms(
            x,
            target,
            input_stats,
            mask,
            step=current_step,
        )
        return loss, loss_dict, x.shape[0]


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="train_deblur")

    task = TrainDeblur(cfg)
    task.run_training()

    task.log("Deblur training completed successfully.")


if __name__ == "__main__":
    main()
