import math
from importlib import resources
from pathlib import Path

from omegaconf import OmegaConf, SCMode

_MISSING = object()


def _strtobool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"y", "yes", "t", "true", "on", "1"}:
        return True
    if normalized in {"n", "no", "f", "false", "off", "0"}:
        return False
    raise ValueError(f"invalid truth value {value!r}")


def _default_config_path() -> str:
    return str(resources.files("fastfib.config").joinpath("config_default.yaml"))


def to_plain_dict(cfg):
    return OmegaConf.to_container(cfg, resolve=True, structured_config_mode=SCMode.DICT)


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


def _as_config_path(value, field_name: str, *, required: bool) -> str:
    out = str(value if value is not None else "").strip()
    if required and not out:
        raise ValueError(f"{field_name} is required.")
    return out


def _as_sigma_vector(raw, field_name: str, *, model_ndim: int | None = None) -> list[float]:
    if raw is None:
        raise ValueError(f"{field_name} is required.")
    try:
        values = [float(v) for v in raw]
    except Exception as exc:
        raise ValueError(f"{field_name} must contain numeric values.") from exc
    if model_ndim is not None:
        if any(v < 0 for v in values):
            raise ValueError(f"{field_name} values must be >= 0.")
        expected_len = 3 if model_ndim == 3 else 2
        if len(values) != expected_len:
            raise ValueError(f"{field_name} must have {expected_len} values when model_ndim={model_ndim}.")
    return values


class _SectionValidator:
    def __init__(self, section, prefix: str):
        self.section = section
        self.prefix = prefix

    def _raw(self, name: str, default):
        if default is _MISSING:
            return OmegaConf.select(self.section, name)
        return OmegaConf.select(self.section, name, default=default)

    def set_int(self, name: str, *, default=_MISSING, min_value: int) -> int:
        value = _as_int(self._raw(name, default), f"{self.prefix}.{name}", min_value=min_value)
        self.section[name] = value
        return value

    def set_count(self, name: str, *, default=_MISSING, min_value: int = 1) -> int:
        value = _as_count(self._raw(name, default), f"{self.prefix}.{name}", min_value=min_value)
        self.section[name] = value
        return value

    def set_float(self, name: str, *, default=_MISSING, min_value: float | None = None) -> float:
        value = _as_float(self._raw(name, default), f"{self.prefix}.{name}", min_value=min_value)
        self.section[name] = value
        return value

    def set_bool(self, name: str, *, default=_MISSING) -> bool:
        value = _as_bool(self._raw(name, default), f"{self.prefix}.{name}")
        self.section[name] = value
        return value

    def set_path(self, name: str, *, default="", required: bool = False) -> str:
        value = _as_config_path(self._raw(name, default), f"{self.prefix}.{name}", required=required)
        self.section[name] = value
        return value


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


def get_effective_deblur_sigma_max(cfg, *, section=None, section_path: str = "train_deblur") -> list[float]:
    raw = (
        OmegaConf.select(section, "sigma_max", default=None)
        if section is not None
        else OmegaConf.select(cfg, f"{section_path}.sigma_max", default=None)
    )
    return _as_sigma_vector(raw, f"{section_path}.sigma_max")


def get_effective_inference_sigma(cfg) -> list[float]:
    return _as_sigma_vector(OmegaConf.select(cfg, "inference.sigma", default=None), "inference.sigma")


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
    raw = (
        OmegaConf.select(section, "fourier_blur_pad_sigma", default=5)
        if section is not None
        else OmegaConf.select(cfg, f"{section_path}.fourier_blur_pad_sigma", default=5)
    )
    return _as_int(raw, f"{section_path}.fourier_blur_pad_sigma", min_value=4)


def _validate_model_section(cfg, *, required: bool) -> None:
    from fastfib.models.record import network_from_config

    section = OmegaConf.select(cfg, "model", default=None)
    if section is None:
        if required:
            raise ValueError("model section is required: it sets the network of the model being created.")
        return
    _SectionValidator(section, "model").set_bool("condition_on_input_stats", default=True)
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

    data = _SectionValidator(cfg.data, "data")
    data.set_int("num_shard_writers", default=4, min_value=1)
    data.set_int("samples_per_shard", default=1024, min_value=1)
    data.set_count("max_workers", default=1)

    cfg.data.patch_shape = patch_shape
    cfg.data.patch_overlap = patch_overlap
    cfg.data.patch_extra_pad = patch_extra_pad
    for key in ("train_load_dir_list", "validation_load_dir_list", "test_load_dir_list"):
        cfg.data[key] = _as_path_pair_list(OmegaConf.select(cfg.data, key, default=[]), f"data.{key}")
    return model_ndim


def _validate_optim_section(cfg, section_name: str) -> None:
    section = OmegaConf.select(cfg, section_name, default=None)
    if section is None:
        raise ValueError(f"{section_name} section is required.")
    optim_section = OmegaConf.select(section, "optim", default=None)
    if optim_section is None:
        raise ValueError(f"{section_name}.optim section is required.")

    prefix = f"{section_name}.optim"
    v = _SectionValidator(optim_section, prefix)

    optim_name = str(OmegaConf.select(optim_section, "optim", default="adamw")).strip().lower()
    if optim_name not in {"adamw", "muon"}:
        raise ValueError(f"{prefix}.optim must be 'adamw' or 'muon', got {optim_name!r}.")
    optim_section.optim = optim_name

    v.set_float("base_lr", default=1e-3, min_value=0.0)
    v.set_float("min_lr", default=0.0, min_value=0.0)
    v.set_float("weight_decay", default=0.0001, min_value=0.0)
    v.set_float("epsilon", default=1e-8, min_value=0.0)

    betas_value = OmegaConf.select(optim_section, "betas", default=[0.9, 0.999])
    try:
        betas = [float(x) for x in betas_value]
    except Exception as exc:
        raise ValueError(f"{prefix}.betas must contain numeric values.") from exc
    if len(betas) != 2:
        raise ValueError(f"{prefix}.betas must have exactly 2 values.")
    optim_section.betas = betas

    total_steps = v.set_int("total_steps", default=1, min_value=1)
    warmup_steps = v.set_int("warmup_steps", default=0, min_value=0)
    if warmup_steps >= total_steps:
        raise ValueError(
            f"{prefix}.warmup_steps ({warmup_steps}) must be smaller than {prefix}.total_steps ({total_steps})."
        )

    fused_adamw = v.set_bool("fused_adamw", default=(optim_name == "adamw"))
    v.set_bool("capturable", default=False)
    if optim_name != "adamw" and fused_adamw:
        raise ValueError(f"{prefix}.fused_adamw can only be enabled when {prefix}.optim='adamw'.")

    v.set_float("muon_lr_ratio", default=1.0, min_value=0.0)
    v.set_float("muon_weight_decay_ratio", default=100.0, min_value=0.0)
    muon_momentum = v.set_float("muon_momentum", default=0.95, min_value=0.0)
    if muon_momentum >= 1.0:
        raise ValueError(f"{prefix}.muon_momentum must be < 1.0.")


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

    v = _SectionValidator(section, section_name)
    sample_shuffle_buffer = v.set_int("sample_shuffle_buffer", default=256, min_value=0)
    sample_shuffle_initial = v.set_int("sample_shuffle_initial", default=64, min_value=0)
    if sample_shuffle_buffer == 0:
        section.sample_shuffle_initial = 0
    elif sample_shuffle_initial == 0:
        raise ValueError(
            f"{section_name}.sample_shuffle_initial must be > 0 when {section_name}.sample_shuffle_buffer is set."
        )

    v.set_bool("deterministic_data_order", default=True)
    v.set_int("val_freq", default=5000, min_value=1)
    v.set_bool("enable_validation", default=False)
    channels_last_3d = v.set_bool("channels_last_3d", default=False)
    if model_ndim == 2 and channels_last_3d:
        raise ValueError(f"{section_name}.channels_last_3d can only be enabled when model_ndim=3.")

    clip_grad = v.set_float("clip_grad", default=5.0, min_value=0.0)
    if clip_grad <= 0.0:
        raise ValueError(f"{section_name}.clip_grad must be > 0.0.")
    v.set_bool("compile", default=True)
    section.detector_order = _as_detector_order(
        OmegaConf.select(
            section,
            "detector_order",
            default=[0, 1] if detector_order_default is None else detector_order_default,
        ),
        f"{section_name}.detector_order",
    )
    v.set_bool("enable_megacache", default=True)
    _as_strict_bool(OmegaConf.select(section, "mixed_precision"), f"{section_name}.mixed_precision")
    for field_name in ("print_freq", "save_freq", "batch_size"):
        v.set_count(field_name)
    v.set_count("num_workers", min_value=0)

    _validate_optim_section(cfg, section_name)
    halt_steps = v.set_count("halt_steps", default=section.optim.total_steps)
    if halt_steps > section.optim.total_steps:
        raise ValueError(
            f"{section_name}.halt_steps ({halt_steps}) must be <= "
            f"{section_name}.optim.total_steps ({section.optim.total_steps})."
        )


def _validate_deblur_specific_section(cfg, section_name: str, *, model_ndim: int, creates_model: bool = True) -> None:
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
    section.fourier_blur_pad_sigma = fourier_blur_pad_sigma

    v = _SectionValidator(section, section_name)
    v.set_float("lambda_anchor", default=1.0, min_value=0.0)
    v.set_float("lambda_zero_consistency", default=0.0, min_value=0.0)
    v.set_int("sigma_ramp_steps", default=4000, min_value=0)
    if not creates_model:
        return
    section.sigma_max = _as_sigma_vector(
        OmegaConf.select(section, "sigma_max", default=None),
        f"{section_name}.sigma_max",
        model_ndim=model_ndim,
    )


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

    detector_order_default = OmegaConf.select(cfg, "train.detector_order", default=[0, 1])
    _validate_training_runtime_section(
        cfg,
        "train_deblur",
        model_ndim=model_ndim,
        detector_order_default=detector_order_default,
    )
    _SectionValidator(cfg.train_deblur, "train_deblur").set_path("base_ckpt", required=(command == "train_deblur"))
    _validate_deblur_specific_section(
        cfg,
        "train_deblur",
        model_ndim=model_ndim,
        creates_model=(command != "inference"),
    )


def _validate_finetune_section(cfg, *, model_ndim: int) -> None:
    section = OmegaConf.select(cfg, "finetune", default=None)
    if section is None:
        raise ValueError("finetune section is required.")
    if OmegaConf.select(section, "base", default=None) is None:
        raise ValueError("finetune.base section is required.")
    if OmegaConf.select(section, "deblur", default=None) is None:
        raise ValueError("finetune.deblur section is required.")

    ft = _SectionValidator(section, "finetune")
    base = _SectionValidator(section.base, "finetune.base")
    deblur = _SectionValidator(section.deblur, "finetune.deblur")

    base_enabled = base.set_bool("enabled", default=True)
    deblur_enabled = deblur.set_bool("enabled", default=True)
    if not base_enabled and not deblur_enabled:
        raise ValueError("At least one fine-tune stage must be enabled.")

    baseline_base = ft.set_path("baseline_base_ckpt", required=bool(base_enabled or deblur_enabled))
    baseline_deblur = ft.set_path("baseline_deblur_ckpt", required=bool(deblur_enabled))

    _validate_training_runtime_section(cfg, "finetune.base", model_ndim=model_ndim)
    _validate_training_runtime_section(
        cfg,
        "finetune.deblur",
        model_ndim=model_ndim,
        detector_order_default=section.base.detector_order,
    )

    base_load = base.set_path("load_ckpt", required=False)
    base_init = base.set_path("init_ckpt", default=baseline_base, required=bool(base_enabled and not base_load))
    if base_enabled and base_load and base_init:
        raise ValueError("finetune.base.load_ckpt and finetune.base.init_ckpt cannot both be set.")

    deblur_load = deblur.set_path("load_ckpt", required=False)
    deblur.set_path("base_ckpt", required=False)
    deblur_init = deblur.set_path(
        "init_deblur_ckpt",
        default=baseline_deblur,
        required=bool(deblur_enabled and not deblur_load),
    )
    if deblur_enabled and deblur_load and deblur_init:
        raise ValueError("finetune.deblur.load_ckpt and finetune.deblur.init_deblur_ckpt cannot both be set.")

    _validate_deblur_specific_section(cfg, "finetune.deblur", model_ndim=model_ndim, creates_model=False)


def _validate_inference_section(cfg, *, model_ndim: int) -> None:
    v = _SectionValidator(cfg.inference, "inference")
    v.set_bool("compile", default=True)
    cfg.inference.detector_order = _as_detector_order(
        OmegaConf.select(cfg.inference, "detector_order", default=[0, 1]),
        "inference.detector_order",
    )
    cfg.inference.quantiles = get_effective_inference_quantiles(cfg)
    cfg.inference.sigma = _as_sigma_vector(
        OmegaConf.select(cfg.inference, "sigma", default=None),
        "inference.sigma",
        model_ndim=model_ndim,
    )
    output_bits = OmegaConf.select(cfg.inference, "output_bits", default=8)
    if output_bits not in (8, 16):
        raise ValueError("inference.output_bits must be 8 or 16.")
    cfg.inference.output_bits = int(output_bits)
    v.set_bool("compress", default=False)
    v.set_path("output_dir", required=False)
    v.set_bool("enable_megacache", default=True)
    for field_name in ("print_freq", "batch_size", "max_save_workers"):
        v.set_count(field_name)
    v.set_count("num_workers", min_value=0)


def _validate_config(cfg, *, command: str | None = None) -> None:
    if command not in {None, "train", "train_deblur", "finetune", "inference", "preprocess"}:
        raise ValueError(f"Unsupported config validation command {command!r}.")
    _reject_unknown_keys(cfg)
    cfg.non_interactive = _as_bool(OmegaConf.select(cfg, "non_interactive", default=False), "non_interactive")
    cfg.seed = _as_int(OmegaConf.select(cfg, "seed", default=-1), "seed", min_value=-1)
    model_ndim = _validate_data_and_model(cfg)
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
