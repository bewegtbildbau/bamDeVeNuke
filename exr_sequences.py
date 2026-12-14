"""Find EXR image sequences in a folder and tell plates from motion-vector (flow) EXRs.

A sequence is files named ``<prefix><frame number><suffix>.exr`` in one folder
(the frame number is the last run of digits before the extension), e.g.
``07_2b_00000.exr`` or ``shot.v002.1001.exr``. Only headers are read.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exr_read  # noqa: E402

__all__ = ["find_sequences", "flow_layers", "is_plate"]

_FRAME_RE = re.compile(r"^(?P<pre>.*?)(?P<num>\d+)(?P<post>[^\d]*\.exr)$", re.IGNORECASE)
_FLOW_COMPS = {"n_u", "n_v", "p_u", "p_v"}


def flow_layers(channels):
    """Names of the complete flow layers (n_u/n_v/p_u/p_v or forward/backward u/v)."""
    import vignette_solve as vs
    comps = {}
    for ch in channels:
        lc = vs._flow_comp(ch)
        if lc:
            comps.setdefault(lc[0], set()).add(lc[1])
    return sorted(L for L, c in comps.items() if c >= _FLOW_COMPS)


def is_plate(channels):
    """An image (not just vectors): R/G/B or a luminance channel at the top level."""
    top = {c for c in channels if "." not in c}
    return bool({"R", "G", "B"} <= top or "Y" in top)


def _pattern(directory, pre, digits, post):
    """printf pattern; one digit count for all frames = zero padded to it, else unpadded."""
    lens = {len(d) for d in digits}
    pad = "%%0%dd" % lens.pop() if len(lens) == 1 else "%d"
    return os.path.join(directory, pre.replace("%", "%%") + pad + post.replace("%", "%%"))


def _seq_name(pre, directory):
    name = pre.rstrip("._- ")
    return name or os.path.basename(os.path.normpath(directory))


def find_sequences(folder, recursive=False, min_frames=2):
    """Every EXR sequence under ``folder``, largest first.

    Each is a dict: ``pattern`` (printf, e.g. ``/p/07_2b_%05d.exr``), ``name``,
    ``dir``, ``frames`` (sorted ints), ``first``, ``last``, ``missing`` (gaps),
    ``width``, ``height``, ``channels``, ``plate`` (bool), ``flow_layers`` (list),
    ``readable`` / ``problems`` (can exr_read decode it).
    """
    groups = {}
    walker = os.walk(folder) if recursive else [(folder, [], os.listdir(folder))]
    for directory, dirs, files in walker:
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in files:
            m = _FRAME_RE.match(fn)
            if not m:
                continue
            key = (directory, m.group("pre"), m.group("post"))
            groups.setdefault(key, {})[int(m.group("num"))] = m.group("num")

    seqs = []
    for (directory, pre, post), frames in groups.items():
        if len(frames) < min_frames:
            continue
        nums = sorted(frames)
        digits = [frames[n] for n in nums]
        seq = {
            "pattern": _pattern(directory, pre, digits, post),
            "name": _seq_name(pre, directory),
            "dir": directory,
            "frames": nums,
            "first": nums[0],
            "last": nums[-1],
            "missing": (nums[-1] - nums[0] + 1) - len(nums),
        }
        try:
            hdr = exr_read.read_header(os.path.join(directory, pre + digits[len(nums) // 2] + post))
        except Exception as e:
            hdr = {"channels": [], "width": 0, "height": 0, "readable": False, "problems": [str(e)]}
        seq.update({"width": hdr["width"], "height": hdr["height"], "channels": hdr["channels"],
                    "readable": hdr["readable"], "problems": hdr["problems"],
                    "plate": is_plate(hdr["channels"]), "flow_layers": flow_layers(hdr["channels"])})
        seqs.append(seq)
    seqs.sort(key=lambda s: (-len(s["frames"]), s["pattern"]))
    return seqs
