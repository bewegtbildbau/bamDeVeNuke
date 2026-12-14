"""Minimal pure-Python EXR writer: stdlib + numpy only (the counterpart of ``exr_read``).

Writes single-part scanline EXRs with HALF or FLOAT channels and ZIP (16
scanline, Nuke's default) or NONE compression. The files read back through
``exr_read``, Nuke, OpenImageIO and OpenEXR. It is used by ``raft_flow`` to
write motion vectors, so writing flow needs no native EXR library either.
"""

from __future__ import annotations

import os
import struct
import zlib
from typing import Dict, Optional

import numpy as np

__all__ = ["write_channels"]

_MAGIC = 20000630
_HALF, _FLOAT = 1, 2
_COMPRESSION = {"none": (0, 1), "zip": (3, 16)}       # name -> (code, lines per block)


def _attr(name: str, typ: str, data: bytes) -> bytes:
    return name.encode("latin-1") + b"\0" + typ.encode("latin-1") + b"\0" + struct.pack("<I", len(data)) + data


def _zip(raw: bytes, level: int) -> bytes:
    """EXR ZIP: split even/odd bytes, delta-predict, then zlib (inverse of exr_read)."""
    a = np.frombuffer(raw, np.uint8)
    t = np.concatenate([a[0::2], a[1::2]])
    d = np.empty_like(t)
    d[0] = t[0]
    d[1:] = (t[1:].astype(np.int16) - t[:-1].astype(np.int16) + 128) & 0xFF
    return zlib.compress(d.tobytes(), level)


def write_channels(path: str, channels: Dict[str, np.ndarray], half: bool = True,
                   compression: str = "zip", level: int = 4,
                   attributes: Optional[Dict[str, str]] = None) -> None:
    """Write ``{name: (H, W) array}`` (row 0 = top) to ``path``.

    All channels share one size. ``half`` stores 16-bit floats, else 32-bit.
    ``attributes`` adds string header attributes (e.g. provenance). The file is
    written to a temporary name and renamed, so readers never see half a frame.
    """
    if not channels:
        raise ValueError("no channels to write")
    names = sorted(channels)                          # EXR stores channels alphabetically
    shapes = {np.shape(channels[n]) for n in names}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError("channels must all be (H, W) arrays of one size; got %s" % sorted(shapes))
    H, W = next(iter(shapes))
    code, lines_per = _COMPRESSION[compression]
    dtype, ptype = (np.float16, _HALF) if half else (np.float32, _FLOAT)
    stack = np.stack([np.asarray(channels[n], np.float32).astype(dtype) for n in names])

    chlist = b"".join(n.encode("latin-1") + b"\0" + struct.pack("<iB3xii", ptype, 0, 1, 1)
                      for n in names) + b"\0"
    box = struct.pack("<iiii", 0, 0, W - 1, H - 1)
    header = struct.pack("<II", _MAGIC, 2)
    header += _attr("channels", "chlist", chlist)
    header += _attr("compression", "compression", bytes([code]))
    header += _attr("dataWindow", "box2i", box)
    header += _attr("displayWindow", "box2i", box)
    header += _attr("lineOrder", "lineOrder", b"\0")
    header += _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    for k, v in sorted((attributes or {}).items()):
        header += _attr(k, "string", str(v).encode("utf-8"))
    header += b"\0"

    n_blocks = (H + lines_per - 1) // lines_per
    blocks = []
    for b in range(n_blocks):
        y0 = b * lines_per
        raw = np.ascontiguousarray(stack[:, y0:y0 + lines_per].transpose(1, 0, 2)).tobytes()
        data = raw
        if code == 3:
            packed = _zip(raw, level)
            if len(packed) < len(raw):
                data = packed
        blocks.append(struct.pack("<ii", y0, len(data)) + data)

    offsets, pos = [], len(header) + 8 * n_blocks
    for blk in blocks:
        offsets.append(pos)
        pos += len(blk)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<%dQ" % n_blocks, *offsets))
        for blk in blocks:
            fh.write(blk)
    os.replace(tmp, path)
