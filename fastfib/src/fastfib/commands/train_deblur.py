from pathlib import Path

import torch

from fastfib.commands.training_loop import TrainingLoopBase
from fastfib.loss import sample_train_sigma as _sample_train_sigma
from fastfib.models.models import get_base_model, get_deblur_model
from fastfib.models.record import make_record, read_record, require_ndim, same_model
from fastfib.models.utils import (
    count_model_params,
    load_ckpt,
    load_deblur_ckpt,
    map_location_for_device,
    save_deblur_ckpt,
    sync_model_across_ranks,
    unwrap_model,
)
from fastfib.utils.utils import get_args, parse_config


class TrainDeblur(TrainingLoopBase):
    section_name = "train_deblur"
    stage_label = "train_deblur"
    megacache_mode = "train_deblur"
    val_summary_key = "total"
    checkpoint_sync_fields = ("base_ckpt",)

    def _sample_train_sigma(self, batch_size: int, *, step: int | None = None) -> torch.Tensor:
        return _sample_train_sigma(
            batch_size=batch_size,
            model_ndim=self.model_ndim,
            sigma_max=self.sigma_max,
            step=self.step if step is None else step,
            ramp_steps=self.sigma_ramp_steps,
            device=self.device,
        )

    def model_spec(self) -> tuple[dict, list[float]]:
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
        self.network, self.sigma_max_values = self.model_spec()
        self.sigma_max = torch.tensor(self.sigma_max_values, device=self.device, dtype=torch.float32)
        self.lambda_anchor = float(self.train_cfg.lambda_anchor)
        self.lambda_zero_consistency = float(self.train_cfg.lambda_zero_consistency)
        self.sigma_ramp_steps = int(self.train_cfg.sigma_ramp_steps)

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
        self._init_training_tools(self.deblur_model)
        self.log(f"# of frozen base parameters = {count_model_params(self.base_model)[0]}")
        self.log(f"# of trainable deblur parameters = {count_model_params(self.deblur_model)[1]}")

    def _write_checkpoint(self, save_ckpt_path: Path, save_step: int) -> bool:
        return save_deblur_ckpt(
            save_ckpt_path,
            base_model=self.base_model,
            deblur_model=self.deblur_model,
            step=save_step,
            optimizer=self.optimizer,
            scaler=self.scaler,
            record=make_record("deblur", self.model_ndim, self.network, self.sigma_max_values),
        )

    def _forward_loss_terms(self, x, target, input_stats, mask, *, step: int):
        sigma = self._sample_train_sigma(x.shape[0], step=step)
        deblur_ops = unwrap_model(self.deblur_model)

        with torch.no_grad(), torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
            y0, guides = self.base_model(x, input_stats=input_stats, return_features=True)
            y0 = y0.detach()
            guides = [guide.detach() for guide in guides]

        with torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
            y_deblur = self.deblur_model(guides, sigma=sigma, input_stats=input_stats)
            y_deblur_blur = deblur_ops.apply_blur_kernel(y_deblur, sigma=sigma)
            objective_terms = {
                "n2n": self._photometric_loss(y_deblur_blur, target, mask),
            }
            if self.lambda_anchor > 0:
                objective_terms["anchor"] = self.lambda_anchor * self._photometric_loss(y_deblur_blur, y0, mask)
            if self.lambda_zero_consistency > 0:
                y_deblur_zero = self.deblur_model(guides, sigma=torch.zeros_like(sigma), input_stats=input_stats)
                objective_terms["zero"] = self.lambda_zero_consistency * self._photometric_loss(y_deblur_zero, y0, mask)
            loss = sum(objective_terms.values())
            loss_dict = dict(objective_terms)
            loss_dict["total"] = loss
        return loss, loss_dict

    def validation_loss_keys(self) -> tuple[str, ...]:
        keys = ["n2n"]
        if self.lambda_anchor > 0:
            keys.append("anchor")
        if self.lambda_zero_consistency > 0:
            keys.append("zero")
        keys.append("total")
        return tuple(keys)

    def enter_eval_mode(self) -> None:
        self.base_model.eval()
        self.deblur_model.eval()

    def compute_validation_loss(self, x, target, input_stats, mask, *, step: int):
        _loss, loss_dict = self._forward_loss_terms(x, target, input_stats, mask, step=step)
        return loss_dict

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

    def compute_training_loss(self, data, *, current_step: int):
        x, target, input_stats, mask = self._unpack_batch(data)
        self.maybe_load_megacache(x)
        loss, loss_dict = self._forward_loss_terms(x, target, input_stats, mask, step=current_step)
        return loss, loss_dict, x.shape[0]


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="train_deblur")

    task = TrainDeblur(cfg)
    task.run_training()

    task.log("Deblur training completed successfully.")


if __name__ == "__main__":
    main()
