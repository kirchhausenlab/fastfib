import sys
from pathlib import Path
from typing import Any

from loguru import logger
from omegaconf import OmegaConf

from fastfib.utils.config import to_plain_dict


def init_dashboard(cfg, *, section_name: str = "train"):
    if cfg.dashboard == "wandb":
        return init_wandb(cfg, section_name=section_name)
    if cfg.dashboard == "disabled":
        return MockDashboard()
    raise NotImplementedError(f"Dashboard {cfg.dashboard} not implemented.")


class MockDashboard:
    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        pass

    def finish(self) -> None:
        pass


def finish_dashboard(dashboard) -> None:
    if dashboard is None:
        return
    finish = getattr(dashboard, "finish", None)
    if callable(finish):
        finish()


def _wandb_section_label(section_name: str) -> str:
    if section_name == "train":
        return "base"
    if section_name == "train_deblur":
        return "deblur"
    return str(section_name).replace("_", "-")


def _wandb_run_name(cfg, section_name: str) -> str:
    exp_dir = str(OmegaConf.select(cfg, "exp_dir", default="")).strip()
    label = _wandb_section_label(section_name)
    return f"{exp_dir}::{label}" if exp_dir else label


def init_wandb(cfg, *, section_name: str = "train"):
    try:
        import wandb
    except ImportError as exc:
        raise ImportError('dashboard: "wandb" needs the wandb package (the fastfib[wandb] extra).') from exc

    config = to_plain_dict(cfg)

    section = OmegaConf.select(cfg, section_name, default=None)
    if section is None:
        raise ValueError(f"{section_name} section is required for W&B logging.")
    train_dir = OmegaConf.select(cfg, f"{section_name}.train_dir", default=None)
    if train_dir is None or str(train_dir).strip() == "":
        raise ValueError(f"{section_name}.train_dir is required for W&B logging.")

    wandb_id_path = Path(str(train_dir)) / "wandb_run_id.txt"

    if wandb_id_path.is_file():
        run_id = wandb_id_path.read_text().strip()
        resume_mode = "allow"
    else:
        run_id = None
        resume_mode = None

    run = wandb.init(
        project=cfg.project,
        name=_wandb_run_name(cfg, section_name),
        group=str(cfg.exp_dir) if str(cfg.exp_dir).strip() else None,
        config=config,
        id=run_id,
        resume=resume_mode,
    )

    if run_id is None:
        wandb_id_path.write_text(run.id)

    return run


def logger_info(message, rank=None):
    if rank == 0 or rank is None:
        logger.info(message)


def set_logger(save_dir):
    logger_path = Path(save_dir) / "runtime.log"
    logger_format = "<green>{time:YYYY/MM/DD HH:mm:ss!UTC}</green> | <level>{level}</level> | <level>{message}</level>"
    logger.remove()
    logger.add(sys.stdout, format=logger_format)
    logger.add(logger_path, format=logger_format)
