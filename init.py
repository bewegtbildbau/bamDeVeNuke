"""bamDeVe startup: runs in the GUI *and* in terminal / farm renders (``nuke -x``).

Registers the "solve on render" callback: when a Write is rendered, every bamDeVe
node upstream of it solves first (see ``vignette_solve.before_render``). menu.py
is not run in terminal mode, so this has to live in init.py. Nuke runs it for
every folder on the plugin path (NUKE_PATH or ``nuke.pluginAddPath``).
"""

import os
import sys

import nuke


def _tool_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        for d in nuke.pluginPath() + sys.path:
            if os.path.isfile(os.path.join(d, "vignette_solve.py")) and os.path.isfile(os.path.join(d, "init.py")):
                return d
    return ""


_BAMDEVE_DIR = _tool_dir()
if _BAMDEVE_DIR and _BAMDEVE_DIR not in sys.path:
    sys.path.insert(0, _BAMDEVE_DIR)


def _bamdeve_before_render():
    # Import from this folder, even if another bamDeVe copy is on the plugin path.
    if _BAMDEVE_DIR:
        if sys.path[:1] != [_BAMDEVE_DIR]:
            sys.path.insert(0, _BAMDEVE_DIR)
        loaded = sys.modules.get("vignette_solve")
        here = os.path.join(_BAMDEVE_DIR, "vignette_solve.py")
        if loaded is not None and os.path.abspath(getattr(loaded, "__file__", "")) != here:
            raise RuntimeError("bamDeVe: vignette_solve was already imported from %s, not %s - "
                               "remove the other bamDeVe folder from the plugin path"
                               % (loaded.__file__, _BAMDEVE_DIR))
    import vignette_solve
    vignette_solve.before_render()


if not getattr(nuke, "_bamdeve_render_callback", False):    # once, even if on the path twice
    nuke.addBeforeRender(_bamdeve_before_render)
    nuke._bamdeve_render_callback = True
