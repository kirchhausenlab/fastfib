from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastfib.commands.training_loop import TrainingLoopBase
from fastfib.models.models import get_base_model
from fastfib.models.record import make_record, network_from_config, read_record, same_model
from fastfib.models.utils import (
    count_model_params,
    load_ckpt,
    map_location_for_device,
    save_ckpt,
    sync_model_across_ranks,
)
from fastfib.utils.utils import get_args, parse_config


class Train(TrainingLoopBase):
    section_name = "train"
    stage_label = "train"
    megacache_mode = "train"
    val_summary_key = "base"

    def model_network(self) -> dict:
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
        self._init_training_tools(self.model)
        self.log(f"# of model parameters = {count_model_params(self.model)[1]}")

    def _write_checkpoint(self, save_ckpt_path: Path, save_step: int) -> bool:
        return save_ckpt(
            save_ckpt_path,
            self.model,
            save_step,
            self.optimizer,
            self.scaler,
            record=make_record("base", self.model_ndim, self.network),
        )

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
        x, target, input_stats, mask = self._unpack_batch(data)
        self.maybe_load_megacache(x)
        with torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
            pred = self.model(x, input_stats=input_stats)
            loss_dict = {"base": self._photometric_loss(pred, target, mask)}
        return sum(loss_dict.values()), loss_dict, x.shape[0]

    def compute_validation_loss(self, x, target, input_stats, mask, *, step: int):
        _ = step
        model_for_eval = self.model.module if hasattr(self.model, "module") else self.model
        with torch.autocast("cuda", enabled=self.train_cfg.mixed_precision):
            pred = model_for_eval(x, input_stats=input_stats)
            return {"base": self._photometric_loss(pred, target, mask)}


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="train")

    task = Train(cfg)
    task.run_training()

    task.log("Training completed successfully.")


if __name__ == "__main__":
    main()
