"""Headless vignette solve: the gizmo's Analyse + Solve without Nuke (farm / shell).

Point it at a folder: it finds the EXR plate sequences in it, uses motion
vectors that already sit next to a plate (or, if there are none, computes RAFT
flow into a temp folder), then runs the gizmo's code path
(``vignette_solve.probe`` / ``auto_setup`` / ``run_solve``): scans every flow
source, picks the flow v sign, lens model and poly order, and solves. Prints one
JSON line per plate (the fit plus the settings used) to stdout; the analysis
report goes to stderr. Each plate also gets a result folder (default
``<plate folder>/bamDeVe``) with ``<name>.json``, ``<name>_vignette.nk`` and
``<name>_vignette.exr`` (--out, --write).

    # fully automatic: every plate sequence in the folder
    python solve_cli.py /shots/07_2b

    # keep the RAFT flow (Nuke-ready forward/backward EXRs at plate resolution)
    python solve_cli.py /shots/07_2b --save-flow "{parent}/flow/{name}/{name}_flow.####.exr"

    # explicit sequences, as before (no --flow: RAFT flow is computed)
    python solve_cli.py --plate /p/plate.%04d.exr --flow /p/flow.%04d.exr --first 1001 --last 1200

Flow template tokens for --save-flow: {dir} (the plate's folder), {parent} (the
folder above it), {shot} (the plate folder's name), {name} (the sequence name)
and the frame as {frame}, #### or %04d (default: the plate's padding). A
template without a file name is a folder. A rerun finds a complete saved flow
and reuses it.

The scan is skipped when the layer (plus --stride for a chain), --flow-v-sign,
--order and --spherical/--anamorphic are all given. The solve needs only numpy;
RAFT needs torch + torchvision (EXRs are read and written in pure Python).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exr_sequences as es  # noqa: E402
import vignette_solve as vs  # noqa: E402

DEFAULT_SAVE_FLOW = "{dir}/{name}_flow/{name}_flow.{frame}.exr"
DEFAULT_OUT = "{dir}/bamDeVe"
OUT_KINDS = ("json", "nk", "exr")
_FRAME_TOKEN = re.compile(r"\{frame\}|#+|%0?\d*d")


class _HelpFormatter(argparse.HelpFormatter):
    """Show a default only where it says something (not None / False)."""

    def _get_help_string(self, action):
        h = action.help or ""
        if action.default not in (None, False, argparse.SUPPRESS) and "%(default)" not in h:
            h += " (default: %(default)s)"
        return h


class _StderrProgress:
    """Progress callback printing every ~10 % to stderr."""

    def __init__(self, title, total):
        self.title, self.total, self.done, self.shown = title, max(1, total), 0, -1
        print("[vignette] %s" % title, file=sys.stderr)

    def __call__(self, msg):
        self.done += 1
        pct = min(99, int(100 * self.done / self.total)) // 10 * 10
        if pct != self.shown:
            self.shown = pct
            print("[vignette]   %3d%%  %s" % (pct, msg), file=sys.stderr)
        return False

    def close(self):
        pass


def _log(lines):
    for line in lines if isinstance(lines, (list, tuple)) else [lines]:
        print("[vignette] " + line, file=sys.stderr)


# --------------------------------------------------------------------------- #
# sequences and flow paths
# --------------------------------------------------------------------------- #
def _pattern_regex(pattern):
    """Regex matching the file names of a %04d / #### pattern (frame in group 1)."""
    base = os.path.basename(pattern)
    m = _FRAME_TOKEN.search(base)
    if not m:
        raise SystemExit("no frame number (%%04d or ####) in %s" % pattern)
    return re.compile("^" + re.escape(base[:m.start()]) + r"(\d+)" + re.escape(base[m.end():]) + "$")


def frames_on_disk(pattern):
    """Frames of a sequence pattern that exist on disk, sorted."""
    d = os.path.dirname(os.path.abspath(pattern))
    rx = _pattern_regex(pattern)
    try:
        names = os.listdir(d)
    except OSError:
        return []
    fn = vs.pattern_path_fn(pattern)
    out = []
    for n in names:
        m = rx.match(n)
        if m and os.path.join(d, n) == os.path.join(d, os.path.basename(fn(int(m.group(1))))):
            out.append(int(m.group(1)))
    return sorted(set(out))


def _plate_from_pattern(pattern):
    frames = frames_on_disk(pattern)
    if not frames:
        raise SystemExit("no frames found for %s" % pattern)
    base = os.path.basename(pattern)
    m = _FRAME_TOKEN.search(base)
    name = base[:m.start()].rstrip("._- ") or os.path.basename(os.path.dirname(os.path.abspath(pattern)))
    hdr = vs.exr_read.read_header(vs.pattern_path_fn(pattern)(frames[0]))
    return {"pattern": pattern, "name": name, "dir": os.path.dirname(os.path.abspath(pattern)),
            "frames": frames, "first": frames[0], "last": frames[-1],
            "width": hdr["width"], "height": hdr["height"], "channels": hdr["channels"],
            "flow_layers": es.flow_layers(hdr["channels"]), "plate": True}


def flow_out_pattern(template, seq):
    """Resolve a --save-flow template for a plate sequence -> printf pattern."""
    t = os.path.expanduser(template)
    if not _FRAME_TOKEN.search(os.path.basename(t)):
        if t.lower().endswith(".exr"):
            t = t[:-4] + ".{frame}.exr"
        else:
            t = os.path.join(t, "{name}_flow.{frame}.exr")
    pad = re.search(r"%0?\d*d", os.path.basename(seq["pattern"]))
    d = os.path.abspath(seq["dir"])
    tokens = {"{dir}": d, "{parent}": os.path.dirname(d), "{shot}": os.path.basename(d),
              "{name}": seq["name"]}
    for k, v in tokens.items():
        t = t.replace(k, v.replace("%", "%%"))
    t = t.replace("{frame}", pad.group(0) if pad else "%04d")
    return os.path.abspath(t)


def _native_exr_reader():
    """Can this Python decode EXRs exr_read can't (PIZ, DWA, tiled)? (Outside Nuke only.)"""
    for mod in ("OpenImageIO", "OpenEXR", "cv2"):
        try:
            __import__(mod)
            return mod
        except Exception:
            pass
    return None


def _common_prefix(a, b):
    return len(os.path.commonprefix([a.lower(), b.lower()]))


def match_flow(plate, flows, n_plates):
    """A flow sequence from the folder for this plate, or None."""
    if plate["flow_layers"]:
        return plate                                   # vectors in the plate EXRs
    pa = plate["width"] / float(max(1, plate["height"]))
    best, key = None, None
    for f in flows:
        overlap = len(set(f["frames"]) & set(plate["frames"]))
        fa = f["width"] / float(max(1, f["height"]))
        if overlap < 2 or abs(fa / pa - 1.0) > 0.01:
            continue
        k = (_common_prefix(plate["name"], f["name"]), overlap)
        if key is None or k > key:
            best, key = f, k
    if best is not None and (key[0] >= 3 or (n_plates == 1 and len(flows) == 1)):
        return best
    return None


def _runs(frames):
    """Consecutive runs of a sorted frame list."""
    runs, cur = [], []
    for f in frames:
        if cur and f != cur[-1] + 1:
            runs.append(cur)
            cur = []
        cur.append(f)
    if cur:
        runs.append(cur)
    return runs


def make_flow(plate, frames, args, tmp_root):
    """Get flow for these plate frames: reuse a saved one or run RAFT.

    Returns ``(flow pattern for the solve, info dict)``.
    """
    import raft_flow
    plate_fn = vs.pattern_path_fn(plate["pattern"])
    runs = [r for r in _runs(frames) if len(r) >= 2]
    if not runs:
        raise SystemExit("%s: RAFT needs at least 2 consecutive plate frames" % plate["name"])
    todo = [f for r in runs for f in r]

    saved = flow_out_pattern(args.save_flow, plate) if args.save_flow else None
    if saved and not args.raft and raft_flow.flow_complete(vs.pattern_path_fn(saved), todo):
        _log("reusing saved flow %s" % saved)
        return saved, {"flow_source": "saved", "flow": saved}

    outputs, solve_pattern = [], None
    if saved:
        if os.path.abspath(saved) == os.path.abspath(plate["pattern"]):
            raise SystemExit("--save-flow resolves to the plate itself: %s" % saved)
        outputs.append((vs.pattern_path_fn(saved), args.save_flow_res, not args.save_flow_float))
        if args.save_flow_res == "raft":
            solve_pattern = saved
    if solve_pattern is None:                          # small float flow just for the solve
        tmp = tempfile.mkdtemp(prefix="bamdeve_flow_%s_" % re.sub(r"\W", "_", plate["name"]),
                               dir=tmp_root)
        solve_pattern = os.path.join(tmp, "flow.%06d.exr")
        args.tmp_dirs.append(tmp)
        outputs.append((vs.pattern_path_fn(solve_pattern), "raft", False))
    info = None
    prog = _StderrProgress("RAFT flow  %s  (%d frames)" % (plate["name"], len(todo)), len(todo))
    for r in runs:
        info = raft_flow.generate_flow(plate_fn, r, outputs, long_side=args.raft_long_side,
                                       model=args.raft_model, device=args.device,
                                       iters=args.raft_iters, progress=prog, log=_log)
    _log("RAFT flow done (%s, %dx%d)" % (info["device"], info["size"][0], info["size"][1]))
    if saved:
        _log("saved flow: %s" % saved)
    return solve_pattern, {"flow_source": "raft", "flow": saved, "raft": {
        "model": args.raft_model, "device": info["device"], "size": info["size"],
        "iters": args.raft_iters}}


# --------------------------------------------------------------------------- #
# solve (the gizmo's Analyse + Solve)
# --------------------------------------------------------------------------- #
def solve(plate_pattern, flow_pattern, first, last, args):
    plate_fn = vs.pattern_path_fn(plate_pattern)
    flow_fn = vs.pattern_path_fn(flow_pattern)
    rng = (first, last)
    an, lines = vs.probe(plate_fn, flow_fn, rng, rng, (plate_pattern, flow_pattern))
    _log(lines)
    if not an["layers"]:
        raise SystemExit("no flow layer with .n_u/.n_v/.p_u/.p_v found")
    both = vs.solve_range(an)
    if both is None:
        raise SystemExit("no frame has both plate and flow in %d-%d" % rng)
    first, last = both
    if args.layer is not None and args.layer not in an["layers"]:
        raise SystemExit("layer %r not found; have: %s" % (args.layer, ", ".join(sorted(an["layers"]))))

    fixed_source = args.layer is not None and (args.stride is not None or an["gaps"][args.layer] > 1)
    picks, option = {}, None
    if not (fixed_source and args.flow_v_sign is not None and args.order is not None
            and args.fit_aniso is not None):
        opts, picks, scan_lines = vs.auto_setup(
            an, plate_fn, flow_fn, first, last,
            flow_v_sign=-1.0 if args.flow_v_sign is None else args.flow_v_sign,
            fb_thresh=args.fb_thresh, reg_strength=args.reg,
            fit_aniso=True if args.fit_aniso is None else args.fit_aniso,
            progress_factory=_StderrProgress)
        _log(scan_lines)
        usable = [o for o in opts if o["ok"] and (args.layer is None or o["layer"] == args.layer)]
        option = usable[0] if usable else None

    layer = args.layer or (option and option["layer"])
    if layer is None:
        raise SystemExit("the scan found no usable flow source")
    gap = an["gaps"][layer]
    mode = {"direct": 0, "chain": 1}[args.mode] if args.mode else (1 if gap == 1 else 0)
    stride = args.stride or (option["stride"] if option and option["mode"] == mode else None)
    if stride is None:
        if mode == 1:
            raise SystemExit("the scan found no usable chain length for %s - give --stride" % layer)
        stride = gap
    settings = {
        "flow_v_sign": args.flow_v_sign if args.flow_v_sign is not None else picks.get("flow_v_sign"),
        "order": args.order or picks.get("order"),
        "fit_aniso": args.fit_aniso if args.fit_aniso is not None else picks.get("fit_aniso"),
    }
    defaults = {"flow_v_sign": -1.0, "order": 2, "fit_aniso": True}
    settings = {k: (defaults[k] if v is None else v) for k, v in settings.items()}

    try:
        frames = vs.source_frames(an, mode, layer, stride, first, last, args.samples)
    except ValueError as e:
        raise SystemExit(str(e))
    steps = len(frames) if mode == 0 else len(frames) * stride
    res = vs.run_solve(plate_fn, flow_fn, mode, frames, stride, vs._channels(layer),
                       flow_v_sign=settings["flow_v_sign"], order=settings["order"],
                       reg_strength=args.reg, fb_thresh=args.fb_thresh,
                       fit_aniso=settings["fit_aniso"], long_side=args.long_side,
                       progress=_StderrProgress("solving", steps))
    same = option is not None and (option["layer"], option["mode"], option["stride"]) == (layer, mode, stride)
    res.update({"corner_error": option["pred"] if same and option["ok"] else None,
                "independent_samples": option["n_eff"] if same else None})
    res.update({"layer": layer, "mode": "direct" if mode == 0 else "chain", "stride": stride,
                "frames": frames, "n_pairs": len(frames), **settings})
    return res


def _tokens(template, seq):
    t = os.path.expanduser(template)
    d = os.path.abspath(seq["dir"])
    for k, v in {"{dir}": d, "{parent}": os.path.dirname(d), "{shot}": os.path.basename(d),
                 "{name}": seq["name"]}.items():
        t = t.replace(k, v)
    return os.path.abspath(t)


def out_dir(plate, args):
    """The result folder for a plate (created, and checked to be writable), or None."""
    if not args.write:
        return None
    d = _tokens(args.out, plate)
    try:
        os.makedirs(d, exist_ok=True)
    except OSError as e:
        raise SystemExit("%s: cannot create the result folder %s (%s) - use --out" % (plate["name"], d, e))
    if not os.access(d, os.W_OK):
        raise SystemExit("%s: the result folder %s is not writable - use --out" % (plate["name"], d))
    return d


def vignette_field(width, height, k1, k2, k3=0.0, log_aniso=0.0):
    """V at the plate resolution, exactly as the gizmo's own V output (row 0 = top)."""
    import numpy as np
    hd = 0.5 * np.hypot(width, height)
    a = np.exp(log_aniso)
    rx = a * (np.arange(width, dtype=np.float64) - (width - 1) / 2.0) / hd
    ry = (np.arange(height, dtype=np.float64) - (height - 1) / 2.0) / hd / a
    r2 = rx[None, :] ** 2 + ry[:, None] ** 2
    return np.maximum(vs.V_MIN, 1 + r2 * (k1 + r2 * (k2 + r2 * k3))).astype(np.float32)


def write_outputs(plate, out, folder, kinds):
    """<name>.json, <name>_vignette.nk, <name>_vignette.exr in ``folder``; returns the paths."""
    import numpy as np
    import exr_write
    base = os.path.join(folder, plate["name"])
    paths = {}
    if "exr" in kinds:
        paths["exr"] = base + "_vignette.exr"
        v = vignette_field(plate["width"], plate["height"], out["k1"], out["k2"],
                           out.get("k3", 0.0), out.get("log_aniso", 0.0))
        exr_write.write_channels(paths["exr"], {"R": v, "G": v, "B": v, "A": np.ones_like(v)},
                                 half=True, attributes={
                                     "software": "bamDeVe solve_cli",
                                     "bamDeVe/k": "%r %r %r" % (out["k1"], out["k2"], out.get("k3", 0.0)),
                                     "bamDeVe/log_aniso": repr(out.get("log_aniso", 0.0)),
                                     "bamDeVe/plate": plate["pattern"]})
    if "nk" in kinds:
        paths["nk"] = base + "_vignette.nk"
        source = "solve_cli  %s  (%s)" % (os.path.basename(plate["pattern"]), out["solved_at"])
        with open(paths["nk"], "w") as fh:
            fh.write(vs.vignette_node_nk(out, "Vignette_" + plate["name"], source))
    if "json" in kinds:
        paths["json"] = base + ".json"
        out["outputs"] = dict(paths)
        with open(paths["json"], "w") as fh:
            json.dump(out, fh, indent=2, default=str)
    for k in ("exr", "nk", "json"):
        if k in paths:
            _log("wrote %s" % paths[k])
    return paths


def run_plate(plate, flows, n_plates, args):
    """Flow (found / given / RAFT) + solve for one plate sequence -> result dict."""
    lo = plate["first"] if args.first is None else max(args.first, plate["first"])
    hi = plate["last"] if args.last is None else min(args.last, plate["last"])
    frames = [f for f in plate["frames"] if lo <= f <= hi]
    if len(frames) < 2:
        raise SystemExit("%s: fewer than 2 frames in %d-%d" % (plate["name"], lo, hi))
    _log(["", "=== %s  %s  %d frames (%d-%d)  %dx%d" % (
        plate["name"], plate["pattern"], len(frames), lo, hi, plate["width"], plate["height"])])

    folder = out_dir(plate, args)                      # fails before the (long) solve
    t0 = time.time()
    args.tmp_dirs = []
    try:
        if args.flow:
            flow_pattern, info = args.flow, {"flow_source": "given", "flow": args.flow}
        else:
            found = None if args.raft else match_flow(plate, flows, n_plates)
            if found is not None:
                flow_pattern = found["pattern"]
                info = {"flow_source": "folder", "flow": flow_pattern}
                _log("using flow found in the folder: %s" % flow_pattern)
            else:
                flow_pattern, info = make_flow(plate, frames, args, args.tmp_root)
        res = solve(plate["pattern"], flow_pattern, lo, hi, args)
    finally:
        for d in args.tmp_dirs:
            if args.keep_temp:
                _log("temp flow kept: %s" % d)
            else:
                shutil.rmtree(d, ignore_errors=True)
    out = {"plate": plate["pattern"], "name": plate["name"]}
    out.update(info)
    out.update(res)
    out.update({"plate_size": [plate["width"], plate["height"]],
                "solved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "seconds": round(time.time() - t0, 1)})
    if folder:
        out["outputs"] = write_outputs(plate, out, folder, args.write)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Flow template tokens: {dir} {parent} {shot} {name} and the frame as {frame}, "
               "#### or %%04d. Default with a bare --save-flow: " + DEFAULT_SAVE_FLOW.replace("%", "%%"),
        formatter_class=_HelpFormatter)
    ap.add_argument("folder", nargs="?", help="folder to scan for EXR plate sequences")
    src = ap.add_argument_group("sources")
    src.add_argument("--recursive", "-r", action="store_true", help="also scan sub folders")
    src.add_argument("--seq", action="append",
                     help="only plate sequences whose name contains this (repeatable)")
    src.add_argument("--plate", help="plate path pattern (%%04d or ####) instead of a folder")
    src.add_argument("--flow", help="existing flow pattern for --plate (skips RAFT)")
    src.add_argument("--first", type=int, help="first frame to use (default: sequence start)")
    src.add_argument("--last", type=int, help="last frame to use (default: sequence end)")
    src.add_argument("--list", action="store_true", help="only list the sequences found and exit")

    rf = ap.add_argument_group("RAFT flow")
    rf.add_argument("--raft", action="store_true",
                    help="always compute RAFT flow (ignore flow in the folder or a saved one)")
    rf.add_argument("--save-flow", nargs="?", const=DEFAULT_SAVE_FLOW, metavar="TEMPLATE",
                    help="keep the RAFT flow at this path template (bare flag: the default)")
    rf.add_argument("--save-flow-res", choices=["plate", "raft"], default="plate",
                    help="saved flow resolution: the plate's (Nuke-ready) or RAFT's (small)")
    rf.add_argument("--save-flow-float", action="store_true", help="save 32-bit float (default half)")
    rf.add_argument("--raft-long-side", type=int, default=768, help="RAFT working resolution")
    rf.add_argument("--raft-model", choices=["large", "small"], default="large",
                    help="RAFT network (small: ~3x faster, less accurate)")
    rf.add_argument("--raft-iters", type=int, default=12, help="RAFT refinement iterations")
    rf.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    rf.add_argument("--tmp-dir", help="where the temp flow goes (default: system temp)")
    rf.add_argument("--keep-temp", action="store_true", help="do not delete the temp flow")

    sv = ap.add_argument_group("solve (default: picked automatically, like Analyse)")
    sv.add_argument("--layer", help="flow layer, e.g. smartvector_f01_v01 (default: best from the scan)")
    sv.add_argument("--mode", choices=["direct", "chain"],
                    help="default: chain for a gap-1 layer, direct otherwise")
    sv.add_argument("--stride", type=int, help="chain length (chain) / layer gap (direct)")
    sv.add_argument("--samples", type=int, default=vs.DEFAULT_SAMPLES)
    sv.add_argument("--flow-v-sign", type=float, help="default: detected from the footage")
    sv.add_argument("--order", type=int, choices=[2, 3], help="default: hold-out validation")
    lens = sv.add_mutually_exclusive_group()
    lens.add_argument("--spherical", dest="fit_aniso", action="store_false", default=None,
                      help="circular vignette (log_aniso = 0)")
    lens.add_argument("--anamorphic", dest="fit_aniso", action="store_true",
                      help="elliptical vignette (default: hold-out validation)")
    sv.add_argument("--reg", type=float, default=0.5)
    sv.add_argument("--fb-thresh", type=float, default=1.5)
    sv.add_argument("--long-side", type=int, help="default: 768 direct / 640 chain (as the gizmo)")
    sv.add_argument("--json", metavar="PATH", help="also write all results to this JSON file")
    ot = ap.add_argument_group("results per plate")
    ot.add_argument("--out", default=DEFAULT_OUT, metavar="TEMPLATE",
                    help="result folder per plate; tokens {dir} {parent} {shot} {name}")
    ot.add_argument("--write", default=",".join(OUT_KINDS), metavar="KINDS",
                    help="which results to write there: any of json,nk,exr, or none")
    args = ap.parse_args(argv)

    if bool(args.folder) == bool(args.plate):
        ap.error("give a folder or --plate (not both)")
    if args.flow and not args.plate:
        ap.error("--flow goes with --plate (a folder's flow is found automatically)")
    kinds = [k.strip().lower() for k in args.write.split(",") if k.strip()]
    if kinds == ["none"]:
        kinds = []
    bad = [k for k in kinds if k not in OUT_KINDS]
    if bad:
        ap.error("--write: unknown %s (use json, nk, exr or none)" % ", ".join(bad))
    args.write = tuple(kinds)
    args.tmp_root = os.path.abspath(args.tmp_dir) if args.tmp_dir else tempfile.gettempdir()
    os.makedirs(args.tmp_root, exist_ok=True)

    if args.plate:
        plates, flows = [_plate_from_pattern(args.plate)], []
    else:
        if not os.path.isdir(args.folder):
            ap.error("not a folder: %s" % args.folder)
        seqs = es.find_sequences(args.folder, recursive=args.recursive)
        _log("found %d EXR sequence(s) in %s" % (len(seqs), args.folder))
        for s in seqs:
            kind = "+".join(k for k, on in (("plate", s["plate"]), ("flow", s["flow_layers"])) if on) or "?"
            _log("   %-6s %s  %d-%d (%d frames%s)  %dx%d%s" % (
                kind, s["pattern"], s["first"], s["last"], len(s["frames"]),
                ", %d missing" % s["missing"] if s["missing"] else "", s["width"], s["height"],
                "" if s["readable"] else "  NOT READABLE: " + ", ".join(s["problems"])))
        native = _native_exr_reader()
        if native and any(not s["readable"] for s in seqs):
            _log("   (not readable by exr_read: read with %s instead)" % native)
        plates = [s for s in seqs if s["plate"] and (s["readable"] or native)]
        flows = [s for s in seqs if s["flow_layers"] and (s["readable"] or native)]
        # an image+vectors sequence (e.g. SmartVector written with rgba) that another
        # plate uses as its flow is that plate's flow, not a plate of its own
        pure = [s for s in plates if not s["flow_layers"]]
        used = set()
        for p in pure:
            m = match_flow(p, flows, len(pure))
            if m is not None:
                used.add(m["pattern"])
        plates = [s for s in plates if s["pattern"] not in used]
        if args.seq:
            plates = [s for s in plates if any(q.lower() in s["name"].lower() for q in args.seq)]
        if not plates:
            raise SystemExit("no readable EXR plate sequence (R/G/B channels) in %s%s" % (
                args.folder, "" if args.recursive else " - try --recursive"))
    if args.list:
        return []

    results, failed = [], 0
    for plate in plates:
        try:
            res = run_plate(plate, flows, len(plates), args)
        except (SystemExit, Exception) as e:
            if len(plates) == 1:
                raise
            failed += 1
            _log("FAILED %s: %s" % (plate["name"], e))
            res = {"plate": plate["pattern"], "name": plate["name"], "error": str(e)}
        print(json.dumps(res), flush=True)
        results.append(res)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results if len(results) != 1 else results[0], fh, indent=2)
    if failed:
        raise SystemExit("%d of %d plate(s) failed" % (failed, len(plates)))
    return results[0] if args.plate else results       # --plate: one dict, as before


if __name__ == "__main__":
    main()
