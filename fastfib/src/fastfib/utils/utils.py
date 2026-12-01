import sys
import shutil
import argparse
import math
from pathlib import Path
from importlib import resources
from omegaconf import OmegaConf

from fastfib.outputs import OutputNotReplaceable, inputs_inside_problem, mark_output, replace_problem


def _strtobool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"y", "yes", "t", "true", "on", "1"}:
        return True
    if normalized in {"n", "no", "f", "false", "off", "0"}:
        return False
    raise ValueError(f"invalid truth value {value!r}")


def _default_config_path() -> str:
    return str(resources.files("fastfib.config").joinpath("config_default.yaml"))


def get_model_ndim(cfg) -> int:
    model_ndim = OmegaConf.select(cfg, "model_ndim", default=None)
    if type(model_ndim) is not int:
        raise ValueError("model_ndim must be an integer (2 or 3).")
    if model_ndim not in {2, 3}:
        raise ValueError(f"model_ndim must be 2 or 3, got {model_ndim!r}.")
    cfg.model_ndim = model_ndim
    return model_ndim


def _as_int_triplet(values, field_name: str) -> list[int]:
    if len(values) != 3:
        raise ValueError(f"{field_name} must have exactly 3 values.")
    try:
        return [int(v) for v in values]
    except Exception as exc:
        raise ValueError(f"{field_name} must contain numeric values.") from exc


def _as_int(value, field_name: str, *, min_value: int) -> int:
    try:
        out = int(value)
    except Exception as exc:
        raise ValueError(f"{field_name} must be an integer.") from exc
    if out < min_value:
        comparator = "> 0" if min_value == 1 else f">= {min_value}"
        raise ValueError(f"{field_name} must be {comparator}.")
    return out


def _as_count(value, field_name: str, *, min_value: int = 1) -> int:
    """A count that must already be an integer (no conversion from floats or strings)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer.")
    if value < min_value:
        comparator = "> 0" if min_value == 1 else f">= {min_value}"
        raise ValueError(f"{field_name} must be {comparator}.")
    return value


def _as_float(value, field_name: str, *, min_value: float | None = None) -> float:
    try:
        out = float(value)
    except Exception as exc:
        raise ValueError(f"{field_name} must be a float.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite.")
    if min_value is not None and out < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}.")
    return out


def _as_bool(value, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        try:
            return _strtobool(value)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a boolean.") from exc
    raise ValueError(f"{field_name} must be a boolean.")


def _as_strict_bool(value, field_name: str) -> bool:
    """A boolean that must already be one: a string such as "false" is refused, not reinterpreted."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be true or false.")
    return value


def _as_path_pair_list(value, field_name: str) -> list[list[str]]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{field_name} must be a list of [source_0, source_1] pairs.")
    try:
        entries = list(value)
    except TypeError as exc:
        raise ValueError(f"{field_name} must be a list of [source_0, source_1] pairs.") from exc

    pairs: list[list[str]] = []
    for idx, pair in enumerate(entries):
        if isinstance(pair, (str, bytes)):
            raise ValueError(f"{field_name}[{idx}] must be a pair [source_0, source_1].")
        try:
            pair_values = list(pair)
        except TypeError as exc:
            raise ValueError(f"{field_name}[{idx}] must be a pair [source_0, source_1].") from exc
        if len(pair_values) != 2:
            raise ValueError(f"{field_name}[{idx}] must be a pair [source_0, source_1].")
        src0, src1 = pair_values
        if not isinstance(src0, str) or not isinstance(src1, str):
            raise ValueError(f"{field_name}[{idx}] entries must be strings.")
        pairs.append([src0, src1])
    return pairs


def _as_detector_order(value, field_name: str) -> list[int]:
    try:
        order = [int(v) for v in value]
    except Exception as exc:
        raise ValueError(f"{field_name} must be [0, 1] or [1, 0].") from exc
    if order not in ([0, 1], [1, 0]):
        raise ValueError(f"{field_name} must be [0, 1] or [1, 0].")
    return order


_OPTIM_KEYS = frozenset(
    {
        "optim",
        "fused_adamw",
        "capturable",
        "base_lr",
        "min_lr",
        "weight_decay",
        "epsilon",
        "betas",
        "total_steps",
        "warmup_steps",
        "muon_lr_ratio",
        "muon_weight_decay_ratio",
        "muon_momentum",
    }
)
# The settings every training stage (train, train_deblur, finetune.base, finetune.deblur) accepts.
_STAGE_KEYS = frozenset(
    {
        "dataset_dir",
        "detector_order",
        "train_dir",
        "load_ckpt",
        "print_freq",
        "save_freq",
        "val_freq",
        "batch_size",
        "num_workers",
        "sample_shuffle_buffer",
        "sample_shuffle_initial",
        "deterministic_data_order",
        "enable_validation",
        "channels_last_3d",
        "mixed_precision",
        "clip_grad",
        "compile",
        "enable_megacache",
        "megacache_dir",
        "halt_steps",
        "optim",
    }
)
_DEBLUR_STAGE_KEYS = _STAGE_KEYS | {
    "fourier_blur_pad_sigma",
    "lambda_anchor",
    "lambda_zero_consistency",
    "sigma_ramp_steps",
}
# Every key a config may hold, by section; anything else is refused (a misspelt or removed setting
# would otherwise be silently ignored).
_CONFIG_KEYS = {
    "": frozenset(
        {
            "project",
            "model_ndim",
            "exp_dir",
            "dashboard",
            "non_interactive",
            "seed",
            "data",
            "model",
            "train",
            "train_deblur",
            "finetune",
            "inference",
        }
    ),
    "data": frozenset(
        {
            "dataset_dir",
            "train_load_dir_list",
            "validation_load_dir_list",
            "test_load_dir_list",
            "patch_shape",
            "patch_overlap",
            "patch_extra_pad",
            "max_workers",
            "num_shard_writers",
            "samples_per_shard",
        }
    ),
    "train": _STAGE_KEYS,
    "train.optim": _OPTIM_KEYS,
    "train_deblur": _DEBLUR_STAGE_KEYS | {"base_ckpt", "sigma_max"},
    "train_deblur.optim": _OPTIM_KEYS,
    "finetune": frozenset({"train_dir", "baseline_base_ckpt", "baseline_deblur_ckpt", "base", "deblur"}),
    "finetune.base": _STAGE_KEYS | {"enabled", "init_ckpt"},
    "finetune.base.optim": _OPTIM_KEYS,
    "finetune.deblur": _DEBLUR_STAGE_KEYS | {"enabled", "base_ckpt", "init_deblur_ckpt"},
    "finetune.deblur.optim": _OPTIM_KEYS,
    "inference": frozenset(
        {
            "dataset_dir",
            "detector_order",
            "inference_dir",
            "load_ckpt",
            "experiment_index",
            "sigma",
            "quantiles",
            "max_save_workers",
            "print_freq",
            "batch_size",
            "num_workers",
            "compile",
            "enable_megacache",
            "megacache_dir",
            "output_dir",
            "output_bits",
            "compress",
        }
    ),
}


def _reject_unknown_keys(cfg) -> None:
    from fastfib.models.record import NETWORK_FIELDS

    allowed_by_path = {**_CONFIG_KEYS, "model": frozenset(NETWORK_FIELDS)}
    for path, allowed in allowed_by_path.items():
        section = cfg if path == "" else OmegaConf.select(cfg, path, default=None)
        if section is None:
            continue
        if not OmegaConf.is_dict(section):
            raise ValueError(f"{path} must be a section.")
        unknown = sorted(str(key) for key in section.keys() if key not in allowed)
        if unknown:
            names = ", ".join(f"{path}.{key}" if path else key for key in unknown)
            raise ValueError(f"Unknown config key(s): {names}.")


def _select_section_value(cfg, section, field_name: str, *, default=None):
    if section is not None:
        return OmegaConf.select(section, field_name, default=default)
    return OmegaConf.select(cfg, field_name, default=default)


def get_effective_deblur_sigma_max(cfg, *, section=None, section_path: str = "train_deblur") -> list[float]:
    sigma_max_value = _select_section_value(
        cfg,
        section,
        "sigma_max" if section is not None else f"{section_path}.sigma_max",
        default=None,
    )
    if sigma_max_value is None:
        raise ValueError(f"{section_path}.sigma_max is required.")

    try:
        return [float(v) for v in sigma_max_value]
    except Exception as exc:
        raise ValueError(f"{section_path}.sigma_max must contain numeric values.") from exc


def get_effective_inference_sigma(cfg) -> list[float]:
    inference_sigma_value = OmegaConf.select(cfg, "inference.sigma", default=None)
    if inference_sigma_value is None:
        raise ValueError("inference.sigma is required.")

    try:
        return [float(v) for v in inference_sigma_value]
    except Exception as exc:
        raise ValueError("inference.sigma must contain numeric values.") from exc


def get_effective_inference_quantiles(cfg) -> list[float]:
    quantiles_value = OmegaConf.select(cfg, "inference.quantiles", default=[0.01, 0.98])
    try:
        quantiles = [float(v) for v in quantiles_value]
    except Exception as exc:
        raise ValueError("inference.quantiles must contain numeric values.") from exc
    if len(quantiles) != 2:
        raise ValueError("inference.quantiles must have exactly 2 values.")
    if any(not math.isfinite(v) for v in quantiles):
        raise ValueError("inference.quantiles values must be finite.")
    if any(v < 0.0 or v > 1.0 for v in quantiles):
        raise ValueError("inference.quantiles values must be between 0.0 and 1.0.")
    if quantiles[0] >= quantiles[1]:
        raise ValueError("inference.quantiles lower value must be smaller than upper value.")
    return quantiles


def get_effective_fourier_blur_pad_sigma(cfg, *, section=None, section_path: str = "train_deblur") -> int:
    return _as_int(
        _select_section_value(
            cfg,
            section,
            "fourier_blur_pad_sigma" if section is not None else f"{section_path}.fourier_blur_pad_sigma",
            default=5,
        ),
        f"{section_path}.fourier_blur_pad_sigma",
        min_value=4,
    )


def _validate_model_section(cfg, *, required: bool) -> None:
    """The network a new model is created with (read only by ``train``; every other stage takes the
    network from the checkpoint it starts from)."""
    from fastfib.models.record import network_from_config

    section = OmegaConf.select(cfg, "model", default=None)
    if section is None:
        if required:
            raise ValueError("model section is required: it sets the network of the model being created.")
        return
    section.condition_on_input_stats = _as_bool(
        OmegaConf.select(cfg, "model.condition_on_input_stats", default=True),
        "model.condition_on_input_stats",
    )
    network = network_from_config(section)
    if network["chs_in"] != 1:
        raise ValueError("model.chs_in must be 1.")


def _validate_data_and_model(cfg) -> int:
    model_ndim = get_model_ndim(cfg)
    patch_shape = _as_int_triplet(cfg.data.patch_shape, "data.patch_shape")
    patch_overlap = _as_int_triplet(cfg.data.patch_overlap, "data.patch_overlap")
    patch_extra_pad = _as_int_triplet(cfg.data.patch_extra_pad, "data.patch_extra_pad")

    if any(v <= 0 for v in patch_shape):
        raise ValueError("data.patch_shape values must be > 0.")
    if any(v < 0 for v in patch_overlap):
        raise ValueError("data.patch_overlap values must be >= 0.")
    if any(v < 0 for v in patch_extra_pad):
        raise ValueError("data.patch_extra_pad values must be >= 0.")
    if any(o >= s for o, s in zip(patch_overlap, patch_shape)):
        raise ValueError("Each data.patch_overlap value must be smaller than data.patch_shape.")

    if model_ndim == 2:
        if patch_shape[0] != 1:
            raise ValueError("data.patch_shape[0] must be 1 when model_ndim=2.")
        if patch_overlap[0] != 0:
            raise ValueError("data.patch_overlap[0] must be 0 when model_ndim=2.")
        if patch_extra_pad[0] != 0:
            raise ValueError("data.patch_extra_pad[0] must be 0 when model_ndim=2.")

    num_shard_writers = _as_int(
        OmegaConf.select(cfg, "data.num_shard_writers", default=4),
        "data.num_shard_writers",
        min_value=1,
    )
    samples_per_shard = _as_int(
        OmegaConf.select(cfg, "data.samples_per_shard", default=1024),
        "data.samples_per_shard",
        min_value=1,
    )
    max_workers = _as_count(OmegaConf.select(cfg, "data.max_workers", default=1), "data.max_workers")

    train_load_dir_list = _as_path_pair_list(
        OmegaConf.select(cfg, "data.train_load_dir_list", default=[]),
        "data.train_load_dir_list",
    )
    validation_load_dir_list = _as_path_pair_list(
        OmegaConf.select(cfg, "data.validation_load_dir_list", default=[]),
        "data.validation_load_dir_list",
    )
    test_load_dir_list = _as_path_pair_list(
        OmegaConf.select(cfg, "data.test_load_dir_list", default=[]),
        "data.test_load_dir_list",
    )

    cfg.data.patch_shape = patch_shape
    cfg.data.patch_overlap = patch_overlap
    cfg.data.patch_extra_pad = patch_extra_pad
    cfg.data.train_load_dir_list = train_load_dir_list
    cfg.data.validation_load_dir_list = validation_load_dir_list
    cfg.data.test_load_dir_list = test_load_dir_list
    cfg.data.num_shard_writers = num_shard_writers
    cfg.data.samples_per_shard = samples_per_shard
    cfg.data.max_workers = max_workers
    return model_ndim


def _validate_optim_section(cfg, section_name: str) -> None:
    section = OmegaConf.select(cfg, section_name, default=None)
    if section is None:
        raise ValueError(f"{section_name} section is required.")
    if OmegaConf.select(cfg, f"{section_name}.optim", default=None) is None:
        raise ValueError(f"{section_name}.optim section is required.")

    optim_name = str(OmegaConf.select(cfg, f"{section_name}.optim.optim", default="adamw")).strip().lower()
    if optim_name not in {"adamw", "muon"}:
        raise ValueError(f"{section_name}.optim.optim must be 'adamw' or 'muon', got {optim_name!r}.")
    base_lr = _as_float(
        OmegaConf.select(cfg, f"{section_name}.optim.base_lr", default=1e-3),
        f"{section_name}.optim.base_lr",
        min_value=0.0,
    )
    min_lr = _as_float(
        OmegaConf.select(cfg, f"{section_name}.optim.min_lr", default=0.0),
        f"{section_name}.optim.min_lr",
        min_value=0.0,
    )
    weight_decay = _as_float(
        OmegaConf.select(cfg, f"{section_name}.optim.weight_decay", default=0.0001),
        f"{section_name}.optim.weight_decay",
        min_value=0.0,
    )
    epsilon = _as_float(
        OmegaConf.select(cfg, f"{section_name}.optim.epsilon", default=1e-8),
        f"{section_name}.optim.epsilon",
        min_value=0.0,
    )
    betas_value = OmegaConf.select(cfg, f"{section_name}.optim.betas", default=[0.9, 0.999])
    try:
        betas = [float(v) for v in betas_value]
    except Exception as exc:
        raise ValueError(f"{section_name}.optim.betas must contain numeric values.") from exc
    if len(betas) != 2:
        raise ValueError(f"{section_name}.optim.betas must have exactly 2 values.")
    total_steps = _as_int(
        OmegaConf.select(cfg, f"{section_name}.optim.total_steps", default=1),
        f"{section_name}.optim.total_steps",
        min_value=1,
    )
    warmup_steps = _as_int(
        OmegaConf.select(cfg, f"{section_name}.optim.warmup_steps", default=0),
        f"{section_name}.optim.warmup_steps",
        min_value=0,
    )
    if warmup_steps >= total_steps:
        raise ValueError(
            f"{section_name}.optim.warmup_steps ({warmup_steps}) must be smaller than "
            f"{section_name}.optim.total_steps ({total_steps})."
        )

    fused_default = optim_name == "adamw"
    fused_adamw = _as_bool(
        OmegaConf.select(cfg, f"{section_name}.optim.fused_adamw", default=fused_default),
        f"{section_name}.optim.fused_adamw",
    )
    capturable = _as_bool(
        OmegaConf.select(cfg, f"{section_name}.optim.capturable", default=False),
        f"{section_name}.optim.capturable",
    )
    if optim_name != "adamw" and fused_adamw:
        raise ValueError(
            f"{section_name}.optim.fused_adamw can only be enabled when {section_name}.optim.optim='adamw'."
        )
    muon_lr_ratio = _as_float(
        OmegaConf.select(cfg, f"{section_name}.optim.muon_lr_ratio", default=1.0),
        f"{section_name}.optim.muon_lr_ratio",
        min_value=0.0,
    )
    muon_weight_decay_ratio = _as_float(
        OmegaConf.select(cfg, f"{section_name}.optim.muon_weight_decay_ratio", default=100.0),
        f"{section_name}.optim.muon_weight_decay_ratio",
        min_value=0.0,
    )
    muon_momentum = _as_float(
        OmegaConf.select(cfg, f"{section_name}.optim.muon_momentum", default=0.95),
        f"{section_name}.optim.muon_momentum",
        min_value=0.0,
    )
    if muon_momentum >= 1.0:
        raise ValueError(f"{section_name}.optim.muon_momentum must be < 1.0.")

    section.optim.optim = optim_name
    section.optim.base_lr = base_lr
    section.optim.min_lr = min_lr
    section.optim.weight_decay = weight_decay
    section.optim.epsilon = epsilon
    section.optim.betas = betas
    section.optim.total_steps = total_steps
    section.optim.warmup_steps = warmup_steps
    section.optim.fused_adamw = fused_adamw
    section.optim.capturable = capturable
    section.optim.muon_lr_ratio = muon_lr_ratio
    section.optim.muon_weight_decay_ratio = muon_weight_decay_ratio
    section.optim.muon_momentum = muon_momentum


def _validate_training_runtime_section(
    cfg,
    section_name: str,
    *,
    model_ndim: int,
    detector_order_default=None,
) -> None:
    section = OmegaConf.select(cfg, section_name, default=None)
    if section is None:
        raise ValueError(f"{section_name} section is required.")

    sample_shuffle_buffer = _as_int(
        OmegaConf.select(cfg, f"{section_name}.sample_shuffle_buffer", default=256),
        f"{section_name}.sample_shuffle_buffer",
        min_value=0,
    )
    sample_shuffle_initial = _as_int(
        OmegaConf.select(cfg, f"{section_name}.sample_shuffle_initial", default=64),
        f"{section_name}.sample_shuffle_initial",
        min_value=0,
    )
    if sample_shuffle_buffer == 0:
        sample_shuffle_initial = 0
    elif sample_shuffle_initial == 0:
        raise ValueError(
            f"{section_name}.sample_shuffle_initial must be > 0 when {section_name}.sample_shuffle_buffer is set."
        )

    deterministic_data_order = _as_bool(
        OmegaConf.select(cfg, f"{section_name}.deterministic_data_order", default=True),
        f"{section_name}.deterministic_data_order",
    )
    val_freq = _as_int(
        OmegaConf.select(cfg, f"{section_name}.val_freq", default=5000),
        f"{section_name}.val_freq",
        min_value=1,
    )
    enable_validation = _as_bool(
        OmegaConf.select(cfg, f"{section_name}.enable_validation", default=False),
        f"{section_name}.enable_validation",
    )
    channels_last_3d = _as_bool(
        OmegaConf.select(cfg, f"{section_name}.channels_last_3d", default=False),
        f"{section_name}.channels_last_3d",
    )
    if model_ndim == 2 and channels_last_3d:
        raise ValueError(f"{section_name}.channels_last_3d can only be enabled when model_ndim=3.")

    clip_grad = _as_float(
        OmegaConf.select(cfg, f"{section_name}.clip_grad", default=5.0),
        f"{section_name}.clip_grad",
        min_value=0.0,
    )
    if clip_grad <= 0.0:
        raise ValueError(f"{section_name}.clip_grad must be > 0.0.")
    compile_enabled = _as_bool(
        OmegaConf.select(cfg, f"{section_name}.compile", default=True),
        f"{section_name}.compile",
    )
    detector_order = _as_detector_order(
        OmegaConf.select(
            cfg,
            f"{section_name}.detector_order",
            default=[0, 1] if detector_order_default is None else detector_order_default,
        ),
        f"{section_name}.detector_order",
    )
    enable_megacache = _as_bool(
        OmegaConf.select(cfg, f"{section_name}.enable_megacache", default=True),
        f"{section_name}.enable_megacache",
    )
    _as_strict_bool(OmegaConf.select(cfg, f"{section_name}.mixed_precision"), f"{section_name}.mixed_precision")
    for field_name in ("print_freq", "save_freq", "batch_size"):
        _as_count(OmegaConf.select(cfg, f"{section_name}.{field_name}"), f"{section_name}.{field_name}")
    _as_count(OmegaConf.select(cfg, f"{section_name}.num_workers"), f"{section_name}.num_workers", min_value=0)

    section.sample_shuffle_buffer = sample_shuffle_buffer
    section.sample_shuffle_initial = sample_shuffle_initial
    section.deterministic_data_order = deterministic_data_order
    section.val_freq = val_freq
    section.enable_validation = enable_validation
    section.channels_last_3d = channels_last_3d
    section.clip_grad = clip_grad
    section.compile = compile_enabled
    section.detector_order = detector_order
    section.enable_megacache = enable_megacache
    _validate_optim_section(cfg, section_name)
    # Training may stop before the schedule's end (the learning rate still follows optim.total_steps).
    section.halt_steps = _as_count(
        OmegaConf.select(cfg, f"{section_name}.halt_steps", default=section.optim.total_steps),
        f"{section_name}.halt_steps",
    )
    if section.halt_steps > section.optim.total_steps:
        raise ValueError(
            f"{section_name}.halt_steps ({section.halt_steps}) must be <= "
            f"{section_name}.optim.total_steps ({section.optim.total_steps})."
        )


def _validate_deblur_specific_section(cfg, section_name: str, *, model_ndim: int, creates_model: bool = True) -> None:
    """Deblur training settings; ``sigma_max`` only where a deblur model is created (train_deblur)."""
    section = OmegaConf.select(cfg, section_name, default=None)
    if section is None:
        raise ValueError(f"{section_name} section is required.")

    fourier_blur_pad_sigma = get_effective_fourier_blur_pad_sigma(
        cfg,
        section=section,
        section_path=section_name,
    )
    if fourier_blur_pad_sigma not in {4, 5, 6}:
        raise ValueError(f"{section_name}.fourier_blur_pad_sigma must be one of: 4, 5, 6.")
    lambda_anchor = _as_float(
        OmegaConf.select(cfg, f"{section_name}.lambda_anchor", default=1.0),
        f"{section_name}.lambda_anchor",
        min_value=0.0,
    )
    lambda_zero_consistency = _as_float(
        OmegaConf.select(cfg, f"{section_name}.lambda_zero_consistency", default=0.0),
        f"{section_name}.lambda_zero_consistency",
        min_value=0.0,
    )
    sigma_ramp_steps = _as_int(
        OmegaConf.select(cfg, f"{section_name}.sigma_ramp_steps", default=4000),
        f"{section_name}.sigma_ramp_steps",
        min_value=0,
    )
    section.fourier_blur_pad_sigma = fourier_blur_pad_sigma
    section.lambda_anchor = lambda_anchor
    section.lambda_zero_consistency = lambda_zero_consistency
    section.sigma_ramp_steps = sigma_ramp_steps
    if not creates_model:
        return
    sigma_max = get_effective_deblur_sigma_max(
        cfg,
        section=section,
        section_path=section_name,
    )
    if any(float(v) < 0 for v in sigma_max):
        raise ValueError(f"{section_name}.sigma_max values must be >= 0.")
    expected_sigma_len = 3 if model_ndim == 3 else 2
    if len(sigma_max) != expected_sigma_len:
        raise ValueError(
            f"{section_name}.sigma_max must have {expected_sigma_len} values when model_ndim={model_ndim}."
        )
    section.sigma_max = sigma_max


def _validate_train_deblur_section(
    cfg,
    *,
    model_ndim: int,
    command: str | None,
    inference_uses_base: bool = False,
) -> None:
    if OmegaConf.select(cfg, "train_deblur", default=None) is None:
        if command in {None, "train_deblur"} or (command == "inference" and not inference_uses_base):
            raise ValueError("train_deblur section is required.")
        return

    section = cfg.train_deblur
    detector_order_default = OmegaConf.select(cfg, "train.detector_order", default=[0, 1])
    _validate_training_runtime_section(
        cfg,
        "train_deblur",
        model_ndim=model_ndim,
        detector_order_default=detector_order_default,
    )
    base_ckpt = str(OmegaConf.select(cfg, "train_deblur.base_ckpt", default="")).strip()
    if command == "train_deblur" and not base_ckpt:
        raise ValueError("train_deblur.base_ckpt is required.")
    section.base_ckpt = base_ckpt
    _validate_deblur_specific_section(
        cfg,
        "train_deblur",
        model_ndim=model_ndim,
        creates_model=(command != "inference"),
    )


def _as_config_path(value, field_name: str, *, required: bool) -> str:
    out = str(value if value is not None else "").strip()
    if required and not out:
        raise ValueError(f"{field_name} is required.")
    return out


def _validate_finetune_section(cfg, *, model_ndim: int) -> None:
    section = OmegaConf.select(cfg, "finetune", default=None)
    if section is None:
        raise ValueError("finetune section is required.")
    if OmegaConf.select(cfg, "finetune.base", default=None) is None:
        raise ValueError("finetune.base section is required.")
    if OmegaConf.select(cfg, "finetune.deblur", default=None) is None:
        raise ValueError("finetune.deblur section is required.")

    base = cfg.finetune.base
    deblur = cfg.finetune.deblur
    base.enabled = _as_bool(OmegaConf.select(cfg, "finetune.base.enabled", default=True), "finetune.base.enabled")
    deblur.enabled = _as_bool(OmegaConf.select(cfg, "finetune.deblur.enabled", default=True), "finetune.deblur.enabled")
    if not base.enabled and not deblur.enabled:
        raise ValueError("At least one fine-tune stage must be enabled.")

    cfg.finetune.baseline_base_ckpt = _as_config_path(
        OmegaConf.select(cfg, "finetune.baseline_base_ckpt", default=""),
        "finetune.baseline_base_ckpt",
        required=bool(base.enabled or deblur.enabled),
    )
    cfg.finetune.baseline_deblur_ckpt = _as_config_path(
        OmegaConf.select(cfg, "finetune.baseline_deblur_ckpt", default=""),
        "finetune.baseline_deblur_ckpt",
        required=bool(deblur.enabled),
    )

    _validate_training_runtime_section(cfg, "finetune.base", model_ndim=model_ndim)
    _validate_training_runtime_section(
        cfg,
        "finetune.deblur",
        model_ndim=model_ndim,
        detector_order_default=base.detector_order,
    )

    base.load_ckpt = _as_config_path(
        OmegaConf.select(cfg, "finetune.base.load_ckpt", default=""),
        "finetune.base.load_ckpt",
        required=False,
    )
    base.init_ckpt = _as_config_path(
        OmegaConf.select(cfg, "finetune.base.init_ckpt", default=cfg.finetune.baseline_base_ckpt),
        "finetune.base.init_ckpt",
        required=bool(base.enabled and not base.load_ckpt),
    )
    if base.enabled and base.load_ckpt and base.init_ckpt:
        raise ValueError("finetune.base.load_ckpt and finetune.base.init_ckpt cannot both be set.")

    deblur.load_ckpt = _as_config_path(
        OmegaConf.select(cfg, "finetune.deblur.load_ckpt", default=""),
        "finetune.deblur.load_ckpt",
        required=False,
    )
    deblur.base_ckpt = _as_config_path(
        OmegaConf.select(cfg, "finetune.deblur.base_ckpt", default=""),
        "finetune.deblur.base_ckpt",
        required=False,
    )
    deblur.init_deblur_ckpt = _as_config_path(
        OmegaConf.select(cfg, "finetune.deblur.init_deblur_ckpt", default=cfg.finetune.baseline_deblur_ckpt),
        "finetune.deblur.init_deblur_ckpt",
        required=bool(deblur.enabled and not deblur.load_ckpt),
    )
    if deblur.enabled and deblur.load_ckpt and deblur.init_deblur_ckpt:
        raise ValueError("finetune.deblur.load_ckpt and finetune.deblur.init_deblur_ckpt cannot both be set.")

    _validate_deblur_specific_section(cfg, "finetune.deblur", model_ndim=model_ndim, creates_model=False)


def _validate_inference_section(cfg, *, model_ndim: int) -> None:
    cfg.inference.compile = _as_bool(
        OmegaConf.select(cfg, "inference.compile", default=True),
        "inference.compile",
    )
    cfg.inference.detector_order = _as_detector_order(
        OmegaConf.select(cfg, "inference.detector_order", default=[0, 1]),
        "inference.detector_order",
    )
    inference_quantiles = get_effective_inference_quantiles(cfg)
    inference_sigma = get_effective_inference_sigma(cfg)
    if any(float(v) < 0 for v in inference_sigma):
        raise ValueError("inference.sigma values must be >= 0.")
    expected_sigma_len = 3 if model_ndim == 3 else 2
    if len(inference_sigma) != expected_sigma_len:
        raise ValueError(f"inference.sigma must have {expected_sigma_len} values when model_ndim={model_ndim}.")
    # The model's sigma_max is in its checkpoint: inference checks the strength against it at start.
    cfg.inference.sigma = inference_sigma
    cfg.inference.quantiles = inference_quantiles
    # The saved planes: 8-bit (0–254, 255 masked) or 16-bit (0–65534, 65535 masked), whatever the input.
    output_bits = OmegaConf.select(cfg, "inference.output_bits", default=8)
    if output_bits not in (8, 16):
        raise ValueError("inference.output_bits must be 8 or 16.")
    cfg.inference.output_bits = int(output_bits)
    cfg.inference.compress = _as_bool(
        OmegaConf.select(cfg, "inference.compress", default=False),
        "inference.compress",
    )
    # The planes go to output_dir when it is set, otherwise to <inference_dir>/output.
    cfg.inference.output_dir = str(OmegaConf.select(cfg, "inference.output_dir", default="") or "").strip()
    cfg.inference.enable_megacache = _as_bool(
        OmegaConf.select(cfg, "inference.enable_megacache", default=True),
        "inference.enable_megacache",
    )
    for field_name in ("print_freq", "batch_size", "max_save_workers"):
        _as_count(OmegaConf.select(cfg, f"inference.{field_name}"), f"inference.{field_name}")
    _as_count(OmegaConf.select(cfg, "inference.num_workers"), "inference.num_workers", min_value=0)


def _validate_config(cfg, *, command: str | None = None) -> None:
    if command not in {None, "train", "train_deblur", "finetune", "inference", "preprocess"}:
        raise ValueError(f"Unsupported config validation command {command!r}.")
    _reject_unknown_keys(cfg)
    # True: never prompt (an existing run folder is replaced, or kept when the run resumes).
    cfg.non_interactive = _as_bool(OmegaConf.select(cfg, "non_interactive", default=False), "non_interactive")
    cfg.seed = _as_int(OmegaConf.select(cfg, "seed", default=-1), "seed", min_value=-1)
    model_ndim = _validate_data_and_model(cfg)
    # Only training a new model reads the model section; other commands take the network from a checkpoint.
    if command in {None, "train"}:
        _validate_model_section(cfg, required=command == "train")
    if command == "preprocess":
        return
    if command == "finetune":
        _validate_finetune_section(cfg, model_ndim=model_ndim)
        if OmegaConf.select(cfg, "inference", default=None) is not None:
            _validate_inference_section(cfg, model_ndim=model_ndim)
        return

    inference_uses_base = False
    if command == "inference":
        _validate_inference_section(cfg, model_ndim=model_ndim)
        inference_uses_base = all(float(v) == 0.0 for v in cfg.inference.sigma)

    has_train_section = OmegaConf.select(cfg, "train", default=None) is not None
    has_finetune_section = OmegaConf.select(cfg, "finetune", default=None) is not None
    if has_train_section:
        _validate_training_runtime_section(cfg, "train", model_ndim=model_ndim)
    elif command != "inference" or not has_finetune_section:
        raise ValueError("train section is required.")

    if command in {None, "train_deblur", "inference"} and has_train_section:
        _validate_train_deblur_section(
            cfg,
            model_ndim=model_ndim,
            command=command,
            inference_uses_base=inference_uses_base,
        )
    elif command == "inference" and has_finetune_section:
        _validate_finetune_section(cfg, model_ndim=model_ndim)

    if command is None:
        _validate_inference_section(cfg, model_ndim=model_ndim)


def parse_config(config_path: str, overrides: list[str] | None = None, *, command: str | None = None):
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file {config_path} does not exist")
    base_config = OmegaConf.load(config_path)
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        base_config = OmegaConf.merge(base_config, override_cfg)
    _validate_config(base_config, command=command)
    return base_config


def save_config(path, cfg):
    OmegaConf.save(config=cfg, f=path)


def _parse_cli_overrides(
    parser: argparse.ArgumentParser,
    unknown_args: list[str],
) -> list[str]:
    overrides: list[str] = []
    i = 0
    while i < len(unknown_args):
        token = unknown_args[i]
        if token.startswith("--"):
            key_value = token[2:]
            if key_value == "":
                parser.error("Malformed override '--'. Expected --key value or --key=value.")
            if "=" in key_value:
                key, value = key_value.split("=", 1)
                if key == "":
                    parser.error(f"Malformed override '{token}'. Expected non-empty key before '='.")
                overrides.append(f"{key}={value}")
                i += 1
                continue

            if i + 1 >= len(unknown_args):
                parser.error(f"Missing value for override '{token}'. Use --key value or --key=value.")
            value = unknown_args[i + 1]
            if value.startswith("--"):
                parser.error(f"Missing value for override '{token}'. Got '{value}' instead.")
            overrides.append(f"{key_value}={value}")
            i += 2
            continue

        if "=" in token and not token.startswith("-"):
            key, _value = token.split("=", 1)
            if key == "":
                parser.error(f"Malformed override '{token}'. Expected non-empty key before '='.")
            overrides.append(token)
            i += 1
            continue

        parser.error(
            f"Unrecognized argument '{token}'. Use --key value, --key=value, or key=value for config overrides."
        )
    return overrides


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=_default_config_path())
    args, unknown_args = parser.parse_known_args(argv)
    args.overrides = _parse_cli_overrides(parser, unknown_args)
    return args


def remove_file(path):
    path = Path(path)
    if path.exists():
        path.unlink()


def remove_dir(path):
    shutil.rmtree(Path(path))


def prompt(query):
    sys.stdout.write("%s [y/n]:" % query)
    val = input()

    try:
        ret = _strtobool(val)
    except ValueError:
        sys.stdout.write("please answer with y/n\n")
        return prompt(query)
    return ret


def leave_script(save_dir):
    sys.exit(f"Not overwriting {save_dir}; stopped.")


def _resume_section(cfg, section_name: str):
    if cfg is None:
        return None
    section = OmegaConf.select(cfg, section_name, default=None)
    if section is None:
        raise ValueError(f"{section_name} section is required for resume.")
    return section


def _remove_run_dir(save_dir: Path, inputs) -> None:
    """Delete the folder of an earlier run. Only a folder an earlier FastFIB command created goes, and
    never one that holds an input of this run."""
    problem = inputs_inside_problem(save_dir, inputs) or replace_problem(save_dir, "run")
    if problem:
        raise OutputNotReplaceable(problem)
    remove_dir(save_dir)


def setup_run(
    save_dir,
    cfg=None,
    resumable=True,
    non_interactive=False,
    *,
    resume_section: str = "train",
    inputs=(),
):
    """Prepare the folder of a run; True for a new run, False for a resumed one.

    An existing folder is replaced (without asking when ``non_interactive``) only when an earlier
    FastFIB command created it and none of ``inputs`` (the paths this run reads) lies inside it;
    otherwise the run stops with the reason.
    """
    save_dir = Path(save_dir)
    new_run = True
    if save_dir.exists() or save_dir.is_symlink():
        if non_interactive:
            # Without prompts, a run that asks to resume (its load_ckpt is set) keeps its folder, which
            # holds the checkpoints it continues from; any other run starts over.
            section = OmegaConf.select(cfg, resume_section, default=None) if (cfg is not None and resumable) else None
            if section is not None and str(OmegaConf.select(section, "load_ckpt", default="") or "").strip():
                new_run = False
            else:
                _remove_run_dir(save_dir, inputs)
        else:
            while True:
                if prompt(f"Dir {save_dir} already exists. Would you like to overwrite it?"):
                    _remove_run_dir(save_dir, inputs)
                else:
                    if resumable:
                        if prompt("Would you like to resume the existing session?"):
                            new_run = False
                            section = _resume_section(cfg, resume_section)
                            if section is not None:
                                load_ckpt = OmegaConf.select(section, "load_ckpt", default="")
                                if not str(load_ckpt).strip():
                                    section.load_ckpt = str(save_dir / "last.pt")
                        else:
                            leave_script(save_dir)
                    else:
                        leave_script(save_dir)

                break
    if new_run:
        save_dir.mkdir(parents=True, exist_ok=True)
        mark_output(save_dir, "run")
        if cfg is not None:
            save_config(save_dir / "config.yaml", cfg)
    return new_run
