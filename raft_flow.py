"""RAFT optical flow for a plate sequence, written as Nuke-style motion EXRs.

Every frame f gets one EXR with Nuke's motion layer:
    forward.u / forward.v    f -> f+1   (zero on the last frame)
    backward.u / backward.v  f -> f-1   (zero on the first frame)
in pixels of the EXR's resolution, **y up** (Nuke convention, so the solver's
flow v sign is -1). ``vignette_solve.probe`` reads this as the stride-1 layer
``forward/backward``, which the solve chains to longer baselines.

RAFT runs at ``long_side`` (the plate is area-downsampled first): the vignette is
low-frequency and the solver works at <= 768 px anyway. The flow can be written
twice: at RAFT resolution (small, used for the solve) and/or at the plate
resolution (upsampled, vectors rescaled: ready for VectorBlur etc. in Nuke).

Photometric note (from the bamDeVe research code): plates are linear HDR, RAFT was
trained on display-referred images, so each frame pair is exposure-normalised
together and gamma-encoded *for the flow only*.

Needs torch + torchvision (RAFT weights are downloaded once to the torch cache).
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exr_write  # noqa: E402
import vignette_fit as vf  # noqa: E402

__all__ = ["Raft", "pick_device", "raft_size", "flow_complete", "generate_flow"]

FLOW_CHANNELS = ("forward.u", "forward.v", "backward.u", "backward.v")


def pick_device(name="auto"):
    import torch
    if name and name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def raft_size(height, width, long_side):
    """(h, w) RAFT runs at: the plate scaled so its long side is ``long_side``."""
    s = min(1.0, float(long_side) / max(height, width))
    return max(8, int(round(height * s))), max(8, int(round(width * s)))


class Raft:
    """torchvision RAFT; ``pair`` returns both directions in one batched call."""

    def __init__(self, model="large", device="auto", iters=12):
        import torch
        from torchvision.models import optical_flow as of
        self.torch = torch
        self.device = pick_device(device)
        if model == "small":
            net = of.raft_small(weights=of.Raft_Small_Weights.DEFAULT)
        else:
            net = of.raft_large(weights=of.Raft_Large_Weights.DEFAULT)
        self.net = net.eval().to(self.device)
        self.iters = int(iters)
        self.model = model

    def downsample(self, rgb, size):
        """(H,W,3) linear float -> (3,h,w) float32 tensor on the CPU (area filter)."""
        torch = self.torch
        t = torch.from_numpy(np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
                             .astype(np.float32, copy=False)).permute(2, 0, 1)[None]
        if tuple(t.shape[-2:]) != tuple(size):
            t = torch.nn.functional.interpolate(t, size=size, mode="bilinear",
                                                align_corners=False, antialias=True)
        return t[0].clamp_(min=0.0)

    def _prep(self, a, b):
        """Joint exposure normalisation + gamma, to RAFT's [-1, 1]."""
        torch = self.torch
        both = torch.stack([a, b])
        lum = both.mean(1).flatten()
        k = min(lum.numel(), 200000)
        sub = lum[torch.linspace(0, lum.numel() - 1, k).long()]
        scale = float(torch.quantile(sub, 0.99)) + 1e-6
        return (torch.clamp(both / scale, 0.0, 1.0) ** (1.0 / 2.2)) * 2.0 - 1.0

    def pair(self, a, b):
        """Flow a->b and b->a, each (h,w,2) numpy in pixels, y down (numpy rows)."""
        torch = self.torch
        F = torch.nn.functional
        x = self._prep(a, b).to(self.device)
        h, w = x.shape[-2:]
        pad = (0, (-w) % 8, 0, (-h) % 8)
        x0 = F.pad(x, pad, mode="replicate")
        x1 = F.pad(x.flip(0), pad, mode="replicate")
        with torch.inference_mode():
            fl = self.net(x0, x1, num_flow_updates=self.iters)[-1][:, :, :h, :w]
        fl = fl.permute(0, 2, 3, 1).float().cpu().numpy()
        return fl[0], fl[1]


def _upsample(flow, size, torch):
    """(h,w,2) flow -> (H,W,2) at ``size``, vectors rescaled to the new pixels."""
    h, w = flow.shape[:2]
    H, W = size
    t = torch.from_numpy(np.ascontiguousarray(flow.transpose(2, 0, 1)))[None]
    t = torch.nn.functional.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0]
    t[0] *= W / float(w)
    t[1] *= H / float(h)
    return t.permute(1, 2, 0).numpy()


def _channels(fwd, bwd):
    """numpy (y down) flows -> Nuke motion channels (y up)."""
    return {"forward.u": fwd[..., 0], "forward.v": -fwd[..., 1],
            "backward.u": bwd[..., 0], "backward.v": -bwd[..., 1]}


def flow_complete(path_fn, frames):
    """True if every frame's flow file exists and carries the motion channels."""
    import exr_read
    for f in frames:
        p = path_fn(f)
        if not os.path.isfile(p):
            return False
        try:
            if not set(FLOW_CHANNELS) <= set(exr_read.read_header(p)["channels"]):
                return False
        except Exception:
            return False
    return True


def generate_flow(plate_fn, frames, outputs, long_side=768, model="large", device="auto",
                  iters=12, progress=None, log=None):
    """Run RAFT over consecutive ``frames`` and write one motion EXR per frame.

    ``outputs`` is a list of ``(path_fn, resolution, half)``: ``resolution`` is
    ``"raft"`` (as computed) or ``"plate"`` (upsampled to the plate size).
    ``progress(msg)`` is called once per frame; returning True cancels.
    Returns ``{"device", "size", "seconds"}``.
    """
    frames = sorted(frames)
    if len(frames) < 2 or frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError("RAFT flow needs at least 2 consecutive frames")
    raft = Raft(model, device, iters)
    first_rgb = vf._read_rgb_np(plate_fn(frames[0]))
    if first_rgb.ndim == 2:
        first_rgb = np.repeat(first_rgb[..., None], 3, -1)
    H, W = first_rgb.shape[:2]
    size = raft_size(H, W, long_side)
    if log:
        log("RAFT %s on %s at %dx%d (plate %dx%d), %d frames"
            % (model, raft.device, size[1], size[0], W, H, len(frames)))
    attrs = {"software": "bamDeVe raft_flow (torchvision RAFT %s, %d iters)" % (model, iters),
             "bamDeVe/flow_convention": "forward = f->f+1, backward = f->f-1, pixels, y up"}
    zeros = np.zeros(size + (2,), np.float32)
    t0 = time.time()

    def load(f, rgb=None):
        if rgb is None:
            rgb = vf._read_rgb_np(plate_fn(f))
            if rgb.ndim == 2:
                rgb = np.repeat(rgb[..., None], 3, -1)
        if rgb.shape[:2] != (H, W):
            raise ValueError("frame %d is %dx%d, the sequence starts at %dx%d"
                             % (f, rgb.shape[1], rgb.shape[0], W, H))
        return raft.downsample(rgb, size)

    def write(f, fwd, bwd):
        for path_fn, res, half in outputs:
            if res == "plate" and size != (H, W):
                ch = _channels(_upsample(fwd, (H, W), raft.torch), _upsample(bwd, (H, W), raft.torch))
            else:
                ch = _channels(fwd, bwd)
            exr_write.write_channels(path_fn(f), ch, half=half, attributes=attrs)

    cur = load(frames[0], first_rgb)
    del first_rgb
    bwd_cur = zeros                                   # frame f -> f-1
    for i, f in enumerate(frames):
        if progress is not None and progress("flow %d" % f):
            raise vf.Cancelled("flow %d" % f)
        if i + 1 < len(frames):
            nxt = load(f + 1)
            fwd, bwd_next = raft.pair(cur, nxt)       # f -> f+1, f+1 -> f
        else:
            nxt, fwd, bwd_next = None, zeros, None
        write(f, fwd, bwd_cur)
        cur, bwd_cur = nxt, bwd_next
    return {"device": raft.device, "size": [size[1], size[0]], "seconds": time.time() - t0}
