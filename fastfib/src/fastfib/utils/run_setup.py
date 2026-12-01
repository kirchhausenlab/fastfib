import shutil
import sys
from pathlib import Path

from omegaconf import OmegaConf

from fastfib.outputs import OutputNotReplaceable, inputs_inside_problem, mark_output, replace_problem
from fastfib.utils.config import _strtobool


def remove_file(path):
    path = Path(path)
    if path.exists():
        path.unlink()


def prompt(query):
    sys.stdout.write("%s [y/n]:" % query)
    val = input()

    try:
        ret = _strtobool(val)
    except ValueError:
        sys.stdout.write("please answer with y/n\n")
        return prompt(query)
    return ret


def _remove_run_dir(save_dir: Path, inputs) -> None:
    problem = inputs_inside_problem(save_dir, inputs) or replace_problem(save_dir, "run")
    if problem:
        raise OutputNotReplaceable(problem)
    shutil.rmtree(save_dir)


def setup_run(
    save_dir,
    cfg=None,
    resumable=True,
    non_interactive=False,
    *,
    resume_section: str = "train",
    inputs=(),
):
    save_dir = Path(save_dir)
    new_run = True
    if save_dir.exists() or save_dir.is_symlink():
        if non_interactive:
            section = OmegaConf.select(cfg, resume_section, default=None) if (cfg is not None and resumable) else None
            if section is not None and str(OmegaConf.select(section, "load_ckpt", default="") or "").strip():
                new_run = False
            else:
                _remove_run_dir(save_dir, inputs)
        elif prompt(f"Dir {save_dir} already exists. Would you like to overwrite it?"):
            _remove_run_dir(save_dir, inputs)
        elif resumable and prompt("Would you like to resume the existing session?"):
            new_run = False
            if cfg is not None:
                section = OmegaConf.select(cfg, resume_section, default=None)
                if section is None:
                    raise ValueError(f"{resume_section} section is required for resume.")
                load_ckpt = OmegaConf.select(section, "load_ckpt", default="")
                if not str(load_ckpt).strip():
                    section.load_ckpt = str(save_dir / "last.pt")
        else:
            sys.exit(f"Not overwriting {save_dir}; stopped.")
    if new_run:
        save_dir.mkdir(parents=True, exist_ok=True)
        mark_output(save_dir, "run")
        if cfg is not None:
            OmegaConf.save(config=cfg, f=save_dir / "config.yaml")
    return new_run
