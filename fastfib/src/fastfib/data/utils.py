import numpy as np
import tifffile as tif

from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed

from fastfib.outputs import claim_output
from fastfib.slices import TIFF_SUFFIXES, list_slice_files

# A volume is a folder of TIFF planes; the outputs are TIFF planes.
OUTPUT_SUFFIX = ".tif"


def load_tif_file(path):
    return tif.imread(path)


def save_tif_file(path, data, compress=False):
    if compress:
        tif.imwrite(path, data, compression="zlib", compressionargs={"level": 1})
    else:
        tif.imwrite(path, data)


def fix_patch_shape(patch_shape, shape):
    assert len(patch_shape) == len(shape)
    new_patch_shape = patch_shape.copy()
    for i in range(len(new_patch_shape)):
        if new_patch_shape[i] == -1:
            new_patch_shape[i] = shape[i]
    return new_patch_shape


def get_valid_coords(chunk, max_coord):
    a = np.asarray(chunk)
    before = a < 0
    after = a >= max_coord
    good = ~(before | after)

    pad = [int(before.sum()), int(after.sum())]
    return a[good], pad


def get_volume_pad(args, metadata):
    volume_shape = metadata["shape"]
    patch_shape = fix_patch_shape(args.patch_shape, volume_shape)
    overlap = args.patch_overlap
    extra_pad = args.patch_extra_pad
    step = [ps - o for ps, o in zip(patch_shape, overlap)]
    pad = [[o, 0] for o in overlap]
    for i in range(len(volume_shape)):
        remainder = volume_shape[i] % step[i]
        if remainder != 0:
            pad[i][1] += step[i] - remainder

    axes = [np.arange(-p[0] - e, s + p[1] + e, 1) for p, s, e in zip(pad, volume_shape, extra_pad)]
    axes = [
        [axis[n : n + ps + 2 * e] for n in range(0, len(axis) - 2 * e - o, st)]
        for axis, ps, st, e, o in zip(axes, patch_shape, step, extra_pad, overlap)
    ]

    metadata["patch_shape"] = patch_shape
    metadata["pad"] = pad
    metadata["extra_pad"] = extra_pad
    metadata["axes"] = axes

    return metadata


def normalize_min_max(data, params):
    data = (data - params["min"]) / (params["max"] - params["min"])
    return data


def get_data_files(metadata):
    path = metadata["path"]
    if not path.is_dir():
        raise NotADirectoryError(f"{path} is not a folder of TIFF planes.")
    file_list = list_slice_files(path)
    if not file_list:
        raise FileNotFoundError(f"{path} contains no {'/'.join(TIFF_SUFFIXES)} files.")
    metadata["file_list"] = file_list
    return metadata


def get_data_properties(metadata):
    path = Path(metadata["file_list"][0])
    data = load_tif_file(path)
    metadata["dtype"] = data.dtype
    metadata["shape"] = (len(metadata["file_list"]), *data.shape)
    return metadata


def get_metadata(path):
    metadata = {}
    metadata["path"] = Path(path)
    metadata = get_data_files(metadata)
    metadata = get_data_properties(metadata)

    return metadata


def encode_output(data, global_stats, mask, bits=8):
    """Denoised values → saved plane(s): stretched with the output window to 0…M−1 (254 or 65534),
    rounded once and clipped; masked pixels (``mask`` False) take M (255 or 65535)."""
    if global_stats is None:
        raise ValueError("No output intensity window: the denoised values would be saved unscaled.")
    top, masked_value, dtype = (254, 255, np.uint8) if bits == 8 else (65534, 65535, np.uint16)
    values = normalize_min_max(np.asarray(data, dtype=np.float32), global_stats) * np.float32(top)
    out = np.clip(np.rint(values), 0, top).astype(dtype)
    if mask is not None:
        out[~np.asarray(mask, dtype=bool)] = masked_value
    return out


def save_plane(i, plane, save_dir, metadata, global_stats, mask, bits=8, compress=False):
    filename = metadata["file_list"][i].stem
    plane = encode_output(plane, global_stats, None if mask is None else mask[i], bits)
    save_tif_file(save_dir / (filename + OUTPUT_SUFFIX), plane, compress)


def save_data(cfg, name, data, metadata, global_stats, mask=None, progress=None):
    """Save the output volume as one TIFF per plane; ``progress(stage, done, total)`` is called after each
    plane when given. ``cfg`` is the validated inference section.

    Writing planes stops at the first failed plane, whose error is raised.
    """

    # output_dir, when set, receives the planes directly; otherwise they go to inference_dir/<name>.
    save_dir = Path(cfg.output_dir) if cfg.output_dir else Path(cfg.inference_dir) / name
    # Marked as a denoised volume, so a later Denoise may replace it; a folder holding anything else is refused.
    claim_output(save_dir, "denoise")
    with ThreadPoolExecutor(max_workers=cfg.max_save_workers) as executor:
        futures = [
            executor.submit(
                save_plane, i, data[i], save_dir, metadata, global_stats, mask, cfg.output_bits, cfg.compress
            )
            for i in range(data.shape[0])
        ]
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()
                if progress is not None:
                    progress("save", done, len(futures))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
