from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastfib.logging.logging import logger_info
from fastfib.utils.config import to_plain_dict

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
    return {str(path.relative_to(models_dir)): _hash_file(path) for path in files}


def _plain_config_value(value):
    return to_plain_dict(value) if OmegaConf.is_config(value) else value


def _section_to_dict(section) -> dict:
    if section is None:
        return {}
    if isinstance(section, Mapping):
        return dict(section)
    if OmegaConf.is_config(section):
        converted = to_plain_dict(section)
        return converted if isinstance(converted, dict) else {}
    if hasattr(section, "__dict__"):
        return dict(vars(section))
    return {}


def _cuda_device_info(device) -> tuple[tuple[int, int] | None, str | None]:
    try:
        return torch.cuda.get_device_capability(device), torch.cuda.get_device_name(device)
    except Exception:
        return None, None


def resolve_compile_components(section) -> dict[str, bool]:
    section_dict = _section_to_dict(section)
    if "compile" not in section_dict:
        return {}
    return {"model": bool(section_dict["compile"])}


def _select_config(cfg, path: str, default=None):
    return _plain_config_value(OmegaConf.select(cfg, path, default=default))


def _deblur_model_cache_config(cfg, *, section_path: str = "train_deblur") -> dict:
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
        payload["device_capability"], payload["device_name"] = _cuda_device_info(device)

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
        payload["device_capability"], payload["device_name"] = _cuda_device_info(input_tensor.device)

    signature = _hash_bytes(_json_dumps(payload).encode("utf-8"))
    return signature, payload


def megacache_shape_path(cache_dir: Path, mode: str, shape_signature: str) -> Path:
    return Path(cache_dir) / mode / f"shape_{shape_signature}.bin"


def megacache_try_load(path: Path) -> bool:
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


class TaskMegaCache:
    def __init__(
        self,
        *,
        cfg,
        section,
        run_dir: Path | str,
        mode: str,
        model: dict,
        device,
        rank: int,
        world_size: int,
        log,
        models_dir: Path | None = None,
    ) -> None:
        section_dict = _section_to_dict(section)
        self.compile_components = resolve_compile_components(section)
        compile_enabled = any(self.compile_components.values())
        self.enabled = compile_enabled and bool(section_dict["enable_megacache"])
        self.mode = mode
        self.rank = rank
        self.log = log
        self.loaded = False
        self.should_save = False
        self.saved = False
        self.shape_signature: str | None = None
        self._checked = False
        self.cache_dir: Path | None = None
        self.model_signature: str | None = None

        if not self.enabled:
            return

        default_cache_dir = Path(run_dir).parent / "megacache"
        self.cache_dir = Path(section_dict.get("megacache_dir", str(default_cache_dir)))
        signature, payload = compute_model_signature(
            cfg,
            device,
            _default_models_dir() if models_dir is None else Path(models_dir),
            model=model,
            compiled_components=self.compile_components,
            mode=mode,
        )
        self.model_signature = signature

        if rank == 0:
            status = prepare_model_cache_dir(self.cache_dir, signature, payload, mode=self.mode)
            if status == "matched":
                log("Mega-Cache model signature matched.")
            elif status == "reset":
                log("Mega-Cache model mismatch; cache directory reset.")
            else:
                log("Mega-Cache initialized new cache directory.")

        from fastfib.ddp.utils import sync_nodes

        sync_nodes(world_size, device)

    def maybe_load(self, input_tensor: torch.Tensor, *, mixed_precision: bool) -> None:
        if not self.enabled or self._checked:
            return
        self._checked = True
        shape_signature, _shape_payload = compute_shape_signature(input_tensor, mixed_precision=mixed_precision)
        self.shape_signature = shape_signature
        cache_path = megacache_shape_path(self.cache_dir, self.mode, shape_signature)
        if cache_path.exists():
            self.loaded = megacache_try_load(cache_path)
            self.should_save = not self.loaded
        else:
            self.loaded = False
            self.should_save = True

        if self.rank == 0:
            if self.loaded:
                self.log("Mega-Cache loaded for current input shape.")
            elif self.should_save:
                if cache_path.exists():
                    self.log("Mega-Cache load failed for current input shape; will recompile and overwrite.")
                else:
                    self.log("Mega-Cache miss for current input shape; will save new cache.")

    def save(self) -> None:
        if not self.enabled or self.saved or not self.should_save or self.rank != 0 or self.shape_signature is None:
            return
        cache_path = megacache_shape_path(self.cache_dir, self.mode, self.shape_signature)
        size = megacache_try_save(cache_path)
        if size is not None:
            self.log(f"Mega-Cache saved ({size} bytes).")
            self.saved = True
