import torch
import torch.distributed as dist
from pathlib import Path
from omegaconf import OmegaConf

from fastfib.commands.training_loop import TrainingLoopBase
from fastfib.ddp.utils import sync_nodes
from fastfib.loss import PhotometricLoss
from fastfib.models.models import get_base_model, get_input_memory_format
from fastfib.models.record import make_record, network_from_config, read_record, same_model
from fastfib.models.utils import (
    copy_checkpoint,
    count_model_params,
    load_ckpt,
    map_location_for_device,
    save_ckpt,
    sync_model_across_ranks,
)
from fastfib.optim.optim import get_optimizer
from fastfib.optim.scaler import NativeScaler
from fastfib.utils.utils import (
    get_args,
    get_model_ndim,
    parse_config,
)


class Train(TrainingLoopBase):
    section_name = "train"
    stage_label = "train"
    megacache_mode = "train"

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

    def init_session(self):
        if not hasattr(self, "train_cfg"):
            self.train_cfg = OmegaConf.select(self.cfg, self.section_name)
        self.init_session_common(resume_section=self.section_name)

    def model_network(self) -> dict:
        """The network this stage trains: created from the config's ``model`` section (base training is
        the only stage that creates one). A resumed run must be the model its checkpoint records."""
        network = network_from_config(OmegaConf.select(self.cfg, "model"))
        resume = self.resolve_load_ckpt_path()
        if resume:
            recorded = read_record(resume)
            if not same_model(recorded, make_record("base", self.model_ndim, network)):
                raise ValueError(f"The model section does not match the model recorded in {resume}.")
        return network

    def init_model(self):
        self.network = self.model_network()
        self.model = get_base_model(
            self.model_ndim,
            self.network,
            self.device,
            world_size=self.world_size,
            compile=self.train_cfg.compile,
            channels_last_3d=self.train_cfg.channels_last_3d,
        )
        self.optimizer = get_optimizer(self.model, self.train_cfg)
        self.scaler = NativeScaler(self.train_cfg.mixed_precision)
        self.loss_fn = PhotometricLoss()
        if self.train_cfg.optim.optim == "adamw":
            fused = bool(self.optimizer.defaults.get("fused", False))
            capturable = bool(self.optimizer.defaults.get("capturable", False))
            self.log(f"AdamW settings: fused={fused}, capturable={capturable}")

        self.log(f"# of model parameters = {count_model_params(self.model)[1]}")

    def init_dataloader(self):
        self.init_dataloader_common()

    def save_model(self, step=None):
        save_step = int(self.step if step is None else step)
        zfill = len(str(self.train_cfg.optim.total_steps))
        save_ckpt_path = Path(self.train_cfg.train_dir) / (str(save_step).zfill(zfill) + ".pt")
        checkpoint_written = save_ckpt(
            save_ckpt_path,
            self.model,
            save_step,
            self.optimizer,
            self.scaler,
            record=make_record("base", self.model_ndim, self.network),
        )
        if checkpoint_written:
            save_ckpt_last_path = Path(self.train_cfg.train_dir) / "last.pt"
            copy_checkpoint(save_ckpt_path, save_ckpt_last_path)

    def load_or_initialize_training_state(self) -> int:
        load_ckpt_path = self.resolve_load_ckpt_path()
        if not load_ckpt_path:
            return 0
        return load_ckpt(
            load_ckpt_path,
            self.model,
            self.optimizer,
            self.scaler,
            map_location=map_location_for_device(self.device),
        )

    def sync_training_state(self, step: int) -> int:
        step = super().sync_training_state(step)
        sync_model_across_ranks(self.model, src=0)
        return step

    def compute_training_loss(self, data, *, current_step: int):
        _ = current_step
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
        with torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
            pred = self.model(x, input_stats=input_stats)
            loss_dict = {
                "base": self._photometric_loss(pred, target, mask),
            }
        loss = sum(loss_dict.values())
        return loss, loss_dict, x.shape[0]

    def run_validation_step(self, step: int):
        if not self.enable_validation or self.val_loader is None:
            return None

        self.model.eval()
        model_for_eval = self.model.module if hasattr(self.model, "module") else self.model

        val_loss_sums = {
            "base": torch.zeros((), device=self.device, dtype=torch.float64),
        }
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

                with torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
                    pred = model_for_eval(x, input_stats=input_stats)
                    loss_dict = {
                        "base": self._photometric_loss(pred, target, mask),
                    }
                batch_size = float(x.shape[0])
                sample_count += batch_size

                for key, value in loss_dict.items():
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
            dashboard_payload["val_loss"] = val_loss["base"]
            self.dashboard.log(dashboard_payload, step=self.step)

        self.last_val_loss = val_loss
        sync_nodes(self.world_size, self.device)
        return val_loss


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="train")

    task = Train(cfg)
    task.run_training()

    task.log("Training completed successfully.")


if __name__ == "__main__":
    main()
