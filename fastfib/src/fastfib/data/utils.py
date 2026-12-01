from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile as tif

from fastfib.outputs import claim_output
from fastfib.slices import TIFF_SUFFIXES, list_slice_files

OUTPUT_SUFFIX = ".tif"


def load_tif_file(path):
    return tif.imread(path)


def save_tif_file(path, data, compress=False):
    if compress:
        tif.imwrite(path, data, compression="zlib", compressionargs={"level": 1})
    else:
        tif.imwrite(path, data)


def get_valid_coords(chunk, max_coord):
    a = np.asarray(chunk)
    before = a < 0
    after = a >= max_coord
    good = ~(before | after)
    return a[good], [int(before.sum()), int(after.sum())]


def get_volume_pad(args, metadata):
    volume_shape = metadata["shape"]
    patch_shape = list(args.patch_shape)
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
    return (data - params["min"]) / (params["max"] - params["min"])


def get_metadata(path):
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(f"{path} is not a folder of TIFF planes.")
    file_list = list_slice_files(path)
    if not file_list:
        raise FileNotFoundError(f"{path} contains no {'/'.join(TIFF_SUFFIXES)} files.")
    first_plane = load_tif_file(Path(file_list[0]))
    return {
        "path": path,
        "file_list": file_list,
        "dtype": first_plane.dtype,
        "shape": (len(file_list), *first_plane.shape),
    }


def encode_output(data, global_stats, mask, bits=8):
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
    save_dir = Path(cfg.output_dir) if cfg.output_dir else Path(cfg.inference_dir) / name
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
