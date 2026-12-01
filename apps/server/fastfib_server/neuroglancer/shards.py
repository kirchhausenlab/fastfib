from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from itertools import product
from pathlib import Path

import google_crc32c
import numpy as np
from numcodecs import Blosc
from zarr.codecs import BloscCodec, BloscShuffle, BytesCodec, Crc32cCodec, ShardingCodec
from zarr.codecs.sharding import ShardingCodecIndexLocation
from zarr.core.indexing import morton_order_iter

_EMPTY = np.uint64(2**64 - 1)
_BLOSC_SHUFFLE = {BloscShuffle.noshuffle: 0, BloscShuffle.shuffle: 1, BloscShuffle.bitshuffle: 2}


class ShardWriter:
    def __init__(self, array, array_dir: Path, executor: ThreadPoolExecutor) -> None:
        metadata = array.metadata
        if len(metadata.codecs) != 1 or not isinstance(metadata.codecs[0], ShardingCodec):
            raise ValueError("Shard writer needs an array with a single sharding codec.")
        sharding: ShardingCodec = metadata.codecs[0]
        if sharding.index_location != ShardingCodecIndexLocation.end:
            raise ValueError("Shard writer needs the shard index at the end.")
        index_codecs = list(sharding.index_codecs)
        if not (
            len(index_codecs) == 2
            and isinstance(index_codecs[0], BytesCodec)
            and index_codecs[0].endian is not None
            and index_codecs[0].endian.value == "little"
            and isinstance(index_codecs[1], Crc32cCodec)
        ):
            raise ValueError("Shard writer needs a little-endian shard index with a CRC32C.")
        inner = list(sharding.codecs)
        if not inner or not isinstance(inner[0], BytesCodec) or len(inner) > 2:
            raise ValueError("Shard writer needs inner codecs bytes[, blosc].")
        self._blosc: Blosc | None = None
        if len(inner) == 2:
            blosc = inner[1]
            if not isinstance(blosc, BloscCodec):
                raise ValueError("Shard writer supports only Blosc compression.")
            self._blosc = Blosc(
                cname=blosc.cname.value,
                clevel=blosc.clevel,
                shuffle=_BLOSC_SHUFFLE[blosc.shuffle],
                blocksize=blosc.blocksize,
                typesize=blosc.typesize,
            )
        self._dtype = np.dtype(array.dtype)
        endian = inner[0].endian
        self._stored_dtype = (
            self._dtype.newbyteorder("<" if endian is None or endian.value == "little" else ">")
            if self._dtype.itemsize > 1
            else self._dtype
        )
        self._fill = np.asarray(array.fill_value, dtype=self._dtype)
        self.shape = tuple(int(v) for v in array.shape)
        self.shard_shape = tuple(int(v) for v in metadata.chunk_grid.chunk_shape)
        self.chunk_shape = tuple(int(v) for v in sharding.chunk_shape)
        self._chunks_per_shard = tuple(s // c for s, c in zip(self.shard_shape, self.chunk_shape, strict=True))
        self._morton = list(morton_order_iter(self._chunks_per_shard))
        self._metadata = metadata
        self._dir = array_dir
        self._executor = executor

    def _is_fill(self, chunk: np.ndarray) -> bool:
        if self._dtype.kind == "f" and self._fill == 0:
            return not np.any(chunk.view(f"u{self._dtype.itemsize}"))
        if self._dtype.kind in "iub" and self._fill == 0:
            return not np.any(chunk)
        return bool(np.array_equal(chunk, np.broadcast_to(self._fill, chunk.shape), equal_nan=True))

    def _encode_chunk(self, block: np.ndarray, region: tuple[slice, ...]) -> bytes | None:
        part = block[region]
        if part.shape != self.chunk_shape:
            padded = np.full(self.chunk_shape, self._fill, dtype=self._dtype)
            padded[tuple(slice(0, n) for n in part.shape)] = part
            part = padded
        if self._is_fill(part):
            return None
        raw = np.ascontiguousarray(part, dtype=self._stored_dtype)
        if self._blosc is None:
            return raw.tobytes()
        return bytes(self._blosc.encode(raw.view(np.uint8).reshape(-1)))

    def _write_shard(self, shard_coords: tuple[int, ...], chunks: list[Future | None]) -> None:
        index = np.full((*self._chunks_per_shard, 2), _EMPTY, dtype="<u8")
        parts: list[bytes] = []
        offset = 0
        for coords, future in zip(self._morton, chunks, strict=True):
            data = None if future is None else future.result()
            if not data:
                continue
            index[coords] = (offset, len(data))
            parts.append(data)
            offset += len(data)
        if not parts:
            return
        index_bytes = index.tobytes()
        parts.append(index_bytes)
        parts.append(np.uint32(google_crc32c.value(index_bytes)).astype("<u4").tobytes())
        path = self._dir / self._metadata.encode_chunk_key(shard_coords)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(parts))

    def submit_slab(self, z_start: int, block: np.ndarray) -> list[Future]:
        shard_z = self.shard_shape[0]
        if z_start % shard_z or tuple(block.shape[1:]) != self.shape[1:]:
            raise ValueError("Slab must start on a shard boundary and cover the whole plane.")
        z_stop = z_start + int(block.shape[0])
        if z_stop != self.shape[0] and z_stop % shard_z:
            raise ValueError("Slab must end on a shard boundary or at the array end.")
        if block.dtype != self._dtype:
            raise ValueError(f"Slab dtype {block.dtype} does not match array dtype {self._dtype}.")
        grid = [range(-(-size // step)) for size, step in zip(self.shape[1:], self.shard_shape[1:], strict=True)]
        jobs: list[tuple[tuple[int, ...], list[Future | None]]] = []
        for sz in range(z_start // shard_z, -(-z_stop // shard_z)):
            for sy, sx in product(*grid):
                shard_coords = (sz, sy, sx)
                origin = [c * s for c, s in zip(shard_coords, self.shard_shape, strict=True)]
                origin[0] -= z_start
                chunks: list[Future | None] = []
                for coords in self._morton:
                    starts = [o + c * n for o, c, n in zip(origin, coords, self.chunk_shape, strict=True)]
                    limits = (block.shape[0], self.shape[1], self.shape[2])
                    if any(start >= limit for start, limit in zip(starts, limits, strict=True)):
                        chunks.append(None)
                        continue
                    region = tuple(
                        slice(start, min(start + n, limit))
                        for start, n, limit in zip(starts, self.chunk_shape, limits, strict=True)
                    )
                    chunks.append(self._executor.submit(self._encode_chunk, block, region))
                jobs.append((shard_coords, chunks))
        return [self._executor.submit(self._write_shard, coords, chunks) for coords, chunks in jobs]
