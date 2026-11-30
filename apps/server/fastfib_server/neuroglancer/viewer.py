from __future__ import annotations

import base64
import json
import math
import urllib.parse
from typing import Any


def public_base_url(request_base: str, configured_public_base_url: str | None = None) -> str:
    base = (configured_public_base_url or request_base).strip()
    return base.rstrip("/")


def encode_library_root_token(library_root: str) -> str:
    encoded = base64.urlsafe_b64encode(library_root.encode("utf-8")).decode("ascii")
    return encoded.rstrip("=")


def zarr_source_url(base_url: str, dataset_id: str, relative_path: str, library_root: str | None = None) -> str:
    quoted_dataset = urllib.parse.quote(dataset_id, safe="")
    safe_relative = "/".join(urllib.parse.quote(part, safe="") for part in relative_path.strip("/").split("/"))
    if library_root:
        root_token = encode_library_root_token(library_root)
        return f"{base_url}/api/neuroglancer/data-root/{root_token}/{quoted_dataset}/{safe_relative}/|zarr3:"
    return f"{base_url}/api/neuroglancer/data/{quoted_dataset}/{safe_relative}/|zarr3:"


def zarr_source(base_url: str, dataset_id: str, relative_path: str, library_root: str | None = None) -> dict[str, Any]:
    return {
        "url": zarr_source_url(base_url, dataset_id, relative_path, library_root),
        "subsources": {"bounds": False},
    }


def image_shader() -> str:
    return (
        "#uicontrol float contrast slider(min=0.01, max=4, default=1)\n"
        "#uicontrol float brightness slider(min=-1, max=1, default=0)\n"
        "void main() {\n"
        "  emitGrayscale(toNormalized(getDataValue()) * contrast + brightness);\n"
        "}\n"
    )


def segmentation_volume_shader(color: str | None = None) -> str:
    """Labels above 0 in one color: the layer's "#rrggbb" when it has one, otherwise green."""
    red, green, blue = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)) if color else (0.0, 0.85, 0.45)
    return (
        "#uicontrol float opacity slider(min=0, max=1, default=0.35)\n"
        "void main() {\n"
        "  float v = float(getDataValue());\n"
        "  if (v <= 0.0) { discard; }\n"
        f"  emitRGBA(vec4({red:.4g}, {green:.4g}, {blue:.4g}, opacity));\n"
        "}\n"
    )


def _xyz(manifest: dict[str, Any], key: str, *, positive: bool) -> dict[str, float]:
    """The manifest's ``key`` as finite x, y, z numbers (above 0 when ``positive``), or ValueError."""
    value = manifest.get(key)
    try:
        result = {axis: float(value[axis]) for axis in ("x", "y", "z")}  # type: ignore[index]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Manifest {key} must hold numbers x, y and z, not {value!r}.") from exc
    if not all(math.isfinite(v) and (v > 0 if positive else v >= 0) for v in result.values()):
        raise ValueError(
            f"Manifest {key} must hold finite {'positive' if positive else 'non-negative'} x, y and z: {value!r}."
        )
    return result


def _center_position_xyz(shape_xyz: dict[str, float]) -> list[float]:
    return [max(0.0, shape_xyz[axis] - 1.0) / 2.0 for axis in ("x", "y", "z")]


def box_annotation_layer(box: dict[str, Any], dimensions: dict[str, Any]) -> dict[str, Any]:
    """A manifest box as a Neuroglancer annotation layer holding one axis-aligned box, in voxels."""
    box_id = str(box.get("id") or box.get("name"))
    offset = _xyz(box, "offset_xyz", positive=False)
    size = _xyz(box, "shape_xyz", positive=True)
    return {
        "type": "annotation",
        "name": box_id,
        "source": {"url": "local://annotations", "transform": {"outputDimensions": dimensions}},
        "annotations": [
            {
                "type": "axis_aligned_bounding_box",
                "id": box_id,
                "pointA": [offset[axis] for axis in ("x", "y", "z")],
                "pointB": [offset[axis] + size[axis] for axis in ("x", "y", "z")],
                "description": str(box.get("name") or box_id),
            }
        ],
    }


def build_viewer_state(
    manifest: dict[str, Any],
    *,
    base_url: str,
    layer_ids: list[str] | None = None,
    include_segmentation_volume: bool = False,
    library_root: str | None = None,
) -> dict[str, Any]:
    selected = None if layer_ids is None else set(layer_ids)
    layers: list[dict[str, Any]] = []
    for layer in manifest.get("layers", []):
        layer_id = str(layer.get("id") or layer.get("name"))
        if selected is not None and layer_id not in selected:
            continue
        source = zarr_source(base_url, str(manifest["slug"]), str(layer["relative_path"]), library_root)
        kind = str(layer.get("kind") or "image")
        if kind == "segmentation":
            rendering = layer.get("rendering") if isinstance(layer.get("rendering"), dict) else {}
            color = rendering.get("color") if isinstance(rendering.get("color"), str) else None
            layers.append(
                {
                    "type": "segmentation",
                    "name": layer_id,
                    "source": source,
                    "visible": bool(rendering.get("default_visible", True)),
                    "hideSegmentZero": bool(rendering.get("hide_zero", True)),
                    # Every label in the layer's color; without one, Neuroglancer colors each label itself.
                    **({"segmentDefaultColor": color} if color else {}),
                }
            )
            if include_segmentation_volume:
                layers.append(
                    {
                        "type": "image",
                        "name": f"{layer_id}_3d",
                        "source": source,
                        "visible": bool(rendering.get("volume_render", True)),
                        "volumeRendering": True,
                        "opacity": 0.35,
                        "shader": segmentation_volume_shader(color),
                    }
                )
        else:
            layers.append(
                {
                    "type": "image",
                    "name": layer_id,
                    "source": source,
                    "visible": bool(layer.get("rendering", {}).get("default_visible", True))
                    if isinstance(layer.get("rendering"), dict)
                    else True,
                    "shader": image_shader(),
                }
            )

    voxel = _xyz(manifest, "voxel_size_nm_xyz", positive=True)
    shape = _xyz(manifest, "shape_xyz", positive=False)
    dimensions = {axis: [voxel[axis], "nm"] for axis in ("x", "y", "z")}
    for box in manifest.get("boxes", []):
        box_id = str(box.get("id") or box.get("name"))
        if selected is not None and box_id not in selected:
            continue
        layers.append(box_annotation_layer(box, dimensions))
    return {
        "dimensions": dimensions,
        "position": _center_position_xyz(shape),
        "layers": layers,
        "layout": "4panel",
    }


def build_neuroglancer_url(
    state: dict[str, Any],
    *,
    viewer_base_url: str | None = None,
    dataset_id: str | None = None,
    layer_ids: list[str] | None = None,
    include_segmentation_volume: bool = False,
    library_root: str | None = None,
) -> str:
    encoded = urllib.parse.quote(json.dumps(state, separators=(",", ":")), safe="")
    base = (viewer_base_url or "https://neuroglancer-demo.appspot.com").rstrip("/")
    if viewer_base_url:
        if dataset_id:
            params: list[tuple[str, str]] = [("dataset_id", dataset_id)]
            for layer_id in layer_ids or []:
                params.append(("layer_id", layer_id))
            if include_segmentation_volume:
                params.append(("volume", "1"))
            if library_root:
                params.append(("library_root", library_root))
            return f"{base}/neuroglancer/viewer?{urllib.parse.urlencode(params)}"
        return f"{base}/neuroglancer/viewer#!{encoded}"
    return f"{base}/#!{encoded}"
