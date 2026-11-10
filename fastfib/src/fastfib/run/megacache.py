from __future__ import annotations

from pathlib import Path
import hashlib
import json
import shutil
from collections.abc import Mapping

import torch
from omegaconf import OmegaConf, SCMode

from fastfib.logging.logging import logger_info

_MODEL_SIGNATURE_FILE = "model_signature.json"


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_file(path: Path) -> str:
    return _hash_bytes(path.read_bytes())


def _json_dumps(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(_json_dumps(payload))
    tmp.replace(path)


def _get_model_code_hashes(models_dir: Path) -> dict:
    if not models_dir.exists():
        return {}
    files = sorted(path for path in models_dir.rglob("*.py") if path.is_file())
    hashes = {}
    for path in files:
        rel = str(path.relative_to(models_dir))
        hashes[rel] = _hash_file(path)
    return hashes


def _plain_config_value(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(
            value,
            resolve=True,
            structured_config_mode=SCMode.DICT,
        )
    return value


def _section_to_dict(section) -> dict:
    if section is None:
        return {}
    if isinstance(section, Mapping):
        return dict(section)
    if OmegaConf.is_config(section):
        converted = OmegaConf.to_container(
            section,
            resolve=True,
            structured_config_mode=SCMode.DICT,
        )
        return converted if isinstance(converted, dict) else {}
    if hasattr(section, "__dict__"):
        return dict(vars(section))
    return {}


def resolve_compile_components(section) -> dict[str, bool]:
    """
    Return the model components whose torch.compile state controls MegaCache (``compile`` is a
    validated boolean).
    """
    section_dict = _section_to_dict(section)
    if "compile" not in section_dict:
        return {}
    return {"model": bool(section_dict["compile"])}


def _select_config(cfg, path: str, default=None):
    return _plain_config_value(OmegaConf.select(cfg, path, default=default))


def _deblur_model_cache_config(cfg, *, section_path: str = "train_deblur") -> dict:
    # sigma_max is a train_deblur setting; a fine-tune stage takes it from its checkpoint's record.
    fields = ("sigma_max", "fourier_blur_pad_sigma") if section_path == "train_deblur" else ("fourier_blur_pad_sigma",)
    config = {}
    for field in fields:
        value = _select_config(cfg, f"{section_path}.{field}", default=None)
        if value is not None:
            config[field] = value
    return config


def _inference_uses_deblur(cfg) -> bool | None:
    sigma = _select_config(cfg, "inference.sigma", default=None)
    if sigma is None:
        return None
    try:
        return any(float(value) != 0.0 for value in sigma)
    except Exception:
        return None


def build_cache_signature_config(
    cfg,
    *,
    mode: str | None,
    compiled_components: dict[str, bool],
) -> dict:
    config = {
        "model_ndim": _select_config(cfg, "model_ndim", default=None),
    }

    deblur_section_path = "train_deblur"
    include_deblur = bool(mode == "train_deblur" and compiled_components.get("model", False))
    if mode == "finetune_deblur":
        include_deblur = bool(compiled_components.get("model", False))
        deblur_section_path = "finetune.deblur"
    if mode == "inference":
        inference_uses_deblur = _inference_uses_deblur(cfg)
        config["inference_uses_deblur"] = inference_uses_deblur
        include_deblur = include_deblur or bool(inference_uses_deblur)
        if _select_config(cfg, "train_deblur", default=None) is None:
            deblur_section_path = "finetune.deblur"

    if include_deblur:
        config["deblur"] = _deblur_model_cache_config(cfg, section_path=deblur_section_path)

    return config


def compute_model_signature(
    cfg,
    device,
    models_dir: Path,
    *,
    model: dict,
    compiled_components: dict[str, bool] | None = None,
    mode: str | None = None,
):
    if compiled_components is None:
        compiled_components = {"model": True}
    else:
        compiled_components = {str(name): bool(enabled) for name, enabled in sorted(compiled_components.items())}
    cache_config = build_cache_signature_config(
        cfg,
        mode=mode,
        compiled_components=compiled_components,
    )

    payload = {
        # What the compiled model is built from: its network and, for a deblur model, its sigma_max
        # (from the checkpoint records; configs need not have a model section).
        "model": _plain_config_value(model),
        "cache_config": cache_config,
        "model_code_hashes": _get_model_code_hashes(models_dir),
        "mode": mode,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device_type": "cpu",
        "device_name": None,
        "device_capability": None,
        "compile": any(compiled_components.values()),
        "compiled_components": compiled_components,
    }

    if torch.cuda.is_available():
        payload["device_type"] = "cuda"
        try:
            payload["device_capability"] = torch.cuda.get_device_capability(device)
            payload["device_name"] = torch.cuda.get_device_name(device)
        except Exception:
            payload["device_capability"] = None
            payload["device_name"] = None

    signature = _hash_bytes(_json_dumps(payload).encode("utf-8"))
    return signature, payload


def _default_models_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "models"


def prepare_model_cache_dir(
    cache_dir: Path,
    signature: str,
    payload: dict,
    mode: str | None = None,
) -> str:
    """
    Ensure cache_dir matches the current model signature.
    When mode is provided, the signature/reset scope is cache_dir/mode.
    Returns one of: "matched", "created", "reset".

    A cache folder is reset only when it carries a signature file, which only this function writes.
    A folder that holds something else is not a cache: it is left alone and the run stops.
    """
    cache_dir = Path(cache_dir)
    target_dir = cache_dir if mode is None else cache_dir / mode
    signature_path = target_dir / _MODEL_SIGNATURE_FILE

    status = "created"
    if target_dir.is_symlink() or (target_dir.exists() and not target_dir.is_dir()):
        raise NotADirectoryError(f"The compile cache path is not a folder: {target_dir}")
    if target_dir.exists():
        if not signature_path.exists():
            if any(target_dir.iterdir()):
                raise FileExistsError(
                    f"{target_dir} is not a FastFIB compile cache (it has no {_MODEL_SIGNATURE_FILE}) and is not "
                    "empty; FastFIB does not delete it. Set megacache_dir to another folder."
                )
        else:
            try:
                existing = json.loads(signature_path.read_text())
                existing_sig = existing.get("signature")
            except Exception:
                existing_sig = None
            if existing_sig != signature:
                shutil.rmtree(target_dir, ignore_errors=True)
                status = "reset"
            else:
                status = "matched"

    target_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(signature_path, {"signature": signature, "payload": payload})
    return status


def compute_shape_signature(input_tensor: torch.Tensor, mixed_precision: bool):
    payload = {
        "shape": list(input_tensor.shape),
        "stride": list(input_tensor.stride()),
        "storage_offset": int(input_tensor.storage_offset()),
        "dtype": str(input_tensor.dtype),
        "device_type": input_tensor.device.type,
        "device_name": None,
        "device_capability": None,
        "mixed_precision": bool(mixed_precision),
    }

    if input_tensor.device.type == "cuda":
        try:
            payload["device_capability"] = torch.cuda.get_device_capability(input_tensor.device)
            payload["device_name"] = torch.cuda.get_device_name(input_tensor.device)
        except Exception:
            payload["device_capability"] = None
            payload["device_name"] = None

    signature = _hash_bytes(_json_dumps(payload).encode("utf-8"))
    return signature, payload


def megacache_shape_path(cache_dir: Path, mode: str, shape_signature: str) -> Path:
    return Path(cache_dir) / mode / f"shape_{shape_signature}.bin"


def megacache_try_load(path: Path) -> bool:
    """
    Try to load a previously saved compiler cache blob.
    Returns True if loaded; on any error, logs it and returns False: the cache is optional and the
    model is then compiled again.
    """
    path = Path(path)
    if not path.exists():
        return False
    try:
        blob = path.read_bytes()
        torch.compiler.load_cache_artifacts(blob)
        return True
    except Exception as exc:
        logger_info(f"Mega-Cache load failed; compiling again: {exc}")
        return False


def megacache_try_save(path: Path):
    """
    Save compiler cache artifacts after a compiled forward pass.
    Returns written blob size in bytes, otherwise None (logged; the cache is optional).
    """
    path = Path(path)
    try:
        result = torch.compiler.save_cache_artifacts()
        if not result:
            return None
        blob = result[0] if isinstance(result, tuple) else result
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as stream:
            stream.write(blob)
        return path.stat().st_size
    except Exception as exc:
        logger_info(f"Mega-Cache save failed; the next run compiles again: {exc}")
        return None


def initialize_task_megacache(
    owner,
    *,
    cfg,
    section,
    run_dir: Path | str,
    mode: str,
    model: dict,
    models_dir: Path | None = None,
) -> None:
    """``model`` is what the task builds its compiled model from: ``{"network": ...}``, with
    ``"sigma_max"`` for a deblur model."""
    section_dict = _section_to_dict(section)
    compiled_components = resolve_compile_components(section)
    compile_enabled = any(compiled_components.values())
    megacache_enabled = bool(section_dict["enable_megacache"])
    owner.megacache_compile_components = compiled_components
    owner.megacache_enabled = compile_enabled and megacache_enabled
    owner.megacache_mode = mode
    owner.megacache_loaded = False
    owner.megacache_should_save = False
    owner.saved_megacache = False
    owner.megacache_shape_signature = None
    owner._megacache_checked = False

    if not owner.megacache_enabled:
        return

    default_cache_dir = Path(run_dir).parent / "megacache"
    owner.megacache_dir = Path(section_dict.get("megacache_dir", str(default_cache_dir)))
    signature, payload = compute_model_signature(
        cfg,
        owner.device,
        _default_models_dir() if models_dir is None else Path(models_dir),
        model=model,
        compiled_components=compiled_components,
        mode=mode,
    )
    owner.megacache_model_signature = signature

    if owner.rank == 0:
        status = prepare_model_cache_dir(
            owner.megacache_dir,
            signature,
            payload,
            mode=owner.megacache_mode,
        )
        if status == "matched":
            owner.log("Mega-Cache model signature matched.")
        elif status == "reset":
            owner.log("Mega-Cache model mismatch; cache directory reset.")
        else:
            owner.log("Mega-Cache initialized new cache directory.")

    from fastfib.ddp.utils import sync_nodes

    sync_nodes(owner.world_size, owner.device)


def maybe_load_task_megacache(
    owner,
    input_tensor: torch.Tensor,
    *,
    mixed_precision: bool,
) -> None:
    if not owner.megacache_enabled:
        return
    if getattr(owner, "_megacache_checked", False):
        return

    owner._megacache_checked = True
    shape_signature, _shape_payload = compute_shape_signature(
        input_tensor,
        mixed_precision=mixed_precision,
    )
    owner.megacache_shape_signature = shape_signature

    cache_path = megacache_shape_path(
        owner.megacache_dir,
        owner.megacache_mode,
        shape_signature,
    )
    if cache_path.exists():
        owner.megacache_loaded = megacache_try_load(cache_path)
        owner.megacache_should_save = not owner.megacache_loaded
    else:
        owner.megacache_loaded = False
        owner.megacache_should_save = True

    if owner.rank == 0:
        if owner.megacache_loaded:
            owner.log("Mega-Cache loaded for current input shape.")
        elif owner.megacache_should_save:
            if cache_path.exists():
                owner.log("Mega-Cache load failed for current input shape; will recompile and overwrite.")
            else:
                owner.log("Mega-Cache miss for current input shape; will save new cache.")


def save_task_megacache(owner) -> None:
    if not owner.megacache_enabled or owner.saved_megacache or not owner.megacache_should_save or owner.rank != 0:
        return
    if owner.megacache_shape_signature is None:
        return

    cache_path = megacache_shape_path(
        owner.megacache_dir,
        owner.megacache_mode,
        owner.megacache_shape_signature,
    )
    size = megacache_try_save(cache_path)
    if size is not None:
        owner.log(f"Mega-Cache saved ({size} bytes).")
        owner.saved_megacache = True
