# bamDeVe 1.1

Developed by Erik Schneider / erik@bewegtbildbau.de

Partly developed at Lumatic / https://lumatic.xyz/

Estimate a lens vignette from motion entirely inside Nuke.

It generates the vignette from seeing the same thing at different screen positions.
Therefore not every plate is suitable to achieve a good result.
Camera motion and few lighting changes will most likely give the best results.
If you have multiple plates per lens pick the plate that fits this description most and reuse the Vignette for the rest.
It supports spherical and anamorphic lenses.
There is also a CLI version if you want to integrate it into a pipeline.

A big thank you to Lumatic for allowing me to share this!

## How it works
You pre-render optical flow (SmartVector or Cattery RAFT) to disk, wire the plate + flow
read nodes, and hit **Analyse** and then **Solve** (or **Analyse + Solve** to do both in one go). The button reads the EXRs straight off disk
and fits a vignette formula with a statistical analyses.

![bamDeVe in Nuke](nuke_screenshot.png)

The test footage in the screenshot is from ARRI's
[camera sample footage](https://www.arri.com/en/learn/camera-systems/camera-sample-footage-reference-image).

## One hit / farm: solve on render

Render one frame with a Write below the node and the node does the rest.

This uses a callback and needs the `init.py` of this folder to run at startup: put the folder on
`NUKE_PATH`, or `nuke.pluginAddPath()` it from an `init.py` (see Dependencies). It has
to be on the farm machines' plugin path too.

## Files
- `bamDeVe.nk` — the gizmo
- `menu.py` — adds **bam → bamDeVe** to the Nodes toolbar and the menu bar.
- `init.py` — registers the solve-on-render callback (GUI and terminal / farm renders).
- `vignette_solve.py` — Analyse / Solve: probe, scan, solve and the Vignette node.
- `vignette_fit.py` — numpy-only solver, correspondence building and scoring.
- `exr_read.py` — pure-Python EXR reader.
- `solve_cli.py` — the same Analyse + Solve headless, outside Nuke (optional).
- `exr_sequences.py`, `raft_flow.py`, `exr_write.py` — used by the CLI only: find EXR
  sequences in a folder, compute RAFT flow, write EXRs.

## Command line

Point it at a folder: it finds the EXR plate sequences in it, uses motion vectors
that already sit next to a plate (a sequence with `.n_u/.n_v/.p_u/.p_v` or
`forward/backward` channels), and otherwise computes RAFT flow into a temp folder.
Then it runs the gizmo's Analyse + Solve and prints one JSON line per plate.

```
python solve_cli.py /shots/07_2b                       # everything automatic
python solve_cli.py /shots -r --seq 07_2b              # search sub folders, pick a plate
python solve_cli.py /shots/07_2b --list                # only show what it finds
python solve_cli.py /shots/07_2b --first 100 --last 300

# keep the RAFT flow: Nuke motion EXRs (forward.u/v, backward.u/v) at plate resolution
python solve_cli.py /shots/07_2b --save-flow
python solve_cli.py /shots/07_2b --save-flow "{parent}/flow/{name}/{name}_flow.####.exr"

# explicit sequences (as before; without --flow, RAFT flow is computed)
python solve_cli.py --plate /p/plate.%04d.exr --flow /p/flow.%04d.exr
```

`--save-flow` tokens: `{dir}` (the plate's folder), `{parent}` (the folder above),
`{shot}` (the plate folder's name), `{name}` (the sequence name), and the frame as
`{frame}`, `####` or `%04d` (default: the plate's padding). A template without a file
name is treated as a folder. A bare `--save-flow` writes
`{dir}/{name}_flow/{name}_flow.{frame}.exr`. When the saved flow is complete, a rerun
reuses it (`--raft` forces a new one). `--save-flow-res raft` keeps the small RAFT-resolution
flow instead (the solver, CLI and gizmo, resamples it to the plate; other Nuke nodes such as VectorBlur expect plate-resolution vectors).

RAFT runs at `--raft-long-side` (768) on `--device` (auto: CUDA, then MPS, then CPU).
Results per plate go to a `bamDeVe` folder next to it: `<name>.json` (values, settings,
predicted corner error), `<name>_vignette.nk` (a Vignette node for `nuke.nodePaste()`) and
`<name>_vignette.exr` (V at the plate resolution, the same as the node renders). `--out`
moves that folder (same tokens as `--save-flow`, e.g. `--out "{parent}/vignettes/{name}"`),
`--write json,exr` picks the files, `--write none` writes none. A sequence that holds
vectors (and maybe RGBA too, as SmartVector can write) is used as the flow of the plate next
to it instead of being solved itself.
The analysis report goes to stderr; `--json out.json` also writes all results to one file.
`python solve_cli.py -h` lists every option.

The solve itself needs only numpy. RAFT needs `torch` and `torchvision` (its weights
are downloaded once to the torch cache).

## Dependencies

You need to have numpy available in Nuke.
Example of how to install numpy for Nuke:

~/Nuke17.1v2/python3 -m pip install numpy

Add this folder to your `NUKE_PATH`
or place something like this in your init.py:

```
bamDeVe = os.path.join(
    os.path.expanduser("~"), "bamDeVe", "nuke_tools"
)
if os.path.isdir(bamDeVe):
    nuke.pluginAddPath(bamDeVe)
```

Nuke then runs `init.py` (every start, also farm renders) and `menu.py` (GUI) on startup and the tool is under **bam → bamDeVe**
(Nodes toolbar, menu bar and Tab search). It is pasted connected to the selected node.

The reader supports single-part scanline EXRs with HALF/FLOAT channels and
**NONE / RLE / ZIPS / ZIP** compression (ARRI/ACES plates are ZIPS; Nuke's default
is Zip). If a plate/flow uses PIZ / PXR24 / DWA, re-write it through a Nuke Write
set to **"Zip (16 scanline)"**.
