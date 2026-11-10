from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf, SCMode

from fastfib.commands.train import Train
from fastfib.commands.train_deblur import TrainDeblur
from fastfib.ddp.utils import cleanup, set_DDP
from fastfib.logging.logging import logger_info
from fastfib.models.record import read_record, require_ndim, same_model
from fastfib.models.utils import (
    load_base_weights_only_ckpt,
    load_deblur_weights_only_ckpt,
    load_deblur_ckpt,
    map_location_for_device,
)
from fastfib.utils.utils import get_args, parse_config


class FinetuneBase(Train):
    section_name = "finetune.base"
    stage_label = "finetune.base"
    megacache_mode = "finetune_base"
    checkpoint_sync_fields = ("init_ckpt",)
    persistent_workers = False

    def model_network(self) -> dict:
        """Fine-tuning creates nothing: the network is the one recorded in the model it starts from (a
        base or a self-contained deblur checkpoint), or in its own checkpoint when resumed."""
        start = self.resolve_load_ckpt_path() or self.train_cfg.init_ckpt
        record = read_record(start)
        require_ndim(record, self.model_ndim, start)
        return record["network"]

    def load_or_initialize_training_state(self) -> int:
        load_ckpt_path = self.resolve_load_ckpt_path()
        if load_ckpt_path:
            return super().load_or_initialize_training_state()

        _ = load_base_weights_only_ckpt(
            self.train_cfg.init_ckpt,
            self.model,
            map_location=map_location_for_device(self.device),
        )
        return 0


class FinetuneDeblur(TrainDeblur):
    section_name = "finetune.deblur"
    stage_label = "finetune.deblur"
    megacache_mode = "finetune_deblur"
    checkpoint_sync_fields = ("base_ckpt", "init_deblur_ckpt")
    persistent_workers = False

    def model_spec(self) -> tuple[dict, list[float]]:
        """Fine-tuning creates nothing: network and sigma_max are those recorded in the deblur model it
        starts from (or in its own checkpoint when resumed); the base it builds on must be that network."""
        start = self.resolve_load_ckpt_path() or self.train_cfg.init_deblur_ckpt
        record = read_record(start)
        if record["kind"] != "deblur":
            raise ValueError(f"{start} is a base model; deblur fine-tuning starts from a deblur model.")
        require_ndim(record, self.model_ndim, start)
        base = read_record(self.train_cfg.base_ckpt)
        if not same_model(base, record):
            raise ValueError(f"{self.train_cfg.base_ckpt} is not the network of {start}.")
        return record["network"], record["sigma_max"]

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

        _ = load_base_weights_only_ckpt(
            self.train_cfg.base_ckpt,
            self.base_model,
            map_location=map_location_for_device(self.device),
        )
        _ = load_deblur_weights_only_ckpt(
            self.train_cfg.init_deblur_ckpt,
            self.deblur_model,
            map_location=map_location_for_device(self.device),
        )
        return 0


def _resolved_config_dict(cfg) -> dict:
    return OmegaConf.to_container(
        cfg,
        resolve=True,
        structured_config_mode=SCMode.DICT,
    )


def _write_provenance(cfg, *, base_ran: bool, deblur_ran: bool) -> None:
    root = Path(str(cfg.finetune.train_dir))
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": "finetune",
        "baseline_base_ckpt": str(cfg.finetune.baseline_base_ckpt),
        "baseline_deblur_ckpt": str(cfg.finetune.baseline_deblur_ckpt),
        "base_stage_enabled": bool(cfg.finetune.base.enabled),
        "deblur_stage_enabled": bool(cfg.finetune.deblur.enabled),
        "base_stage_ran": bool(base_ran),
        "deblur_stage_ran": bool(deblur_ran),
        "base_init_ckpt": str(cfg.finetune.base.init_ckpt),
        "deblur_init_ckpt": str(cfg.finetune.deblur.init_deblur_ckpt),
        "selected_deblur_base_ckpt": str(cfg.finetune.deblur.base_ckpt),
        "final_base_ckpt": str(Path(str(cfg.finetune.base.train_dir)) / "last.pt"),
        "final_deblur_ckpt": str(Path(str(cfg.finetune.deblur.train_dir)) / "last.pt"),
        "config": _resolved_config_dict(cfg),
    }
    OmegaConf.save(config=OmegaConf.create(payload), f=root / "finetune_provenance.yaml")


class Finetune:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base_enabled = self.cfg.finetune.base.enabled
        self.deblur_enabled = self.cfg.finetune.deblur.enabled

    def _resolve_deblur_base_ckpt(self) -> None:
        if not self.deblur_enabled:
            return
        configured = str(OmegaConf.select(self.cfg, "finetune.deblur.base_ckpt", default="")).strip()
        if configured:
            self.cfg.finetune.deblur.base_ckpt = configured
            return
        if self.base_enabled:
            self.cfg.finetune.deblur.base_ckpt = str(Path(str(self.cfg.finetune.base.train_dir)) / "last.pt")
        else:
            self.cfg.finetune.deblur.base_ckpt = str(self.cfg.finetune.baseline_base_ckpt)

    def _run_stage(self, stage_type, ddp_state, success_message: str) -> None:
        stage = None
        try:
            stage = stage_type(
                self.cfg,
                ddp_state=ddp_state,
                manage_process_group=False,
            )
            stage.run_training()
            stage.log(success_message)
        finally:
            if stage is not None:
                stage.release_resources()

    def run_training(self):
        self._resolve_deblur_base_ckpt()
        Path(str(self.cfg.finetune.train_dir)).mkdir(parents=True, exist_ok=True)

        ddp_state = set_DDP()
        world_size = int(ddp_state[0])
        rank = int(ddp_state[1])
        base_ran = False
        deblur_ran = False

        try:
            if self.base_enabled:
                self._run_stage(
                    FinetuneBase,
                    ddp_state,
                    "Base fine-tune completed successfully.",
                )
                base_ran = True

            if self.deblur_enabled:
                self._run_stage(
                    FinetuneDeblur,
                    ddp_state,
                    "Deblur fine-tune completed successfully.",
                )
                deblur_ran = True

            if rank == 0:
                _write_provenance(
                    self.cfg,
                    base_ran=base_ran,
                    deblur_ran=deblur_ran,
                )
                logger_info("Fine-tune provenance written.", rank=rank)
        finally:
            cleanup(world_size)


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="finetune")

    task = Finetune(cfg)
    task.run_training()


if __name__ == "__main__":
    main()
