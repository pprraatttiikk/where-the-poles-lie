

import matplotlib.pyplot as plt
import matplotlib as mpl
import warnings

# Toggle here if LaTeX is not installed
USE_LATEX = True


def apply_thesis_style(use_latex: bool = None):
    latex = USE_LATEX if use_latex is None else use_latex

    # Try to enable LaTeX rendering
    if latex:
        try:
            _check_latex()
            mpl.rcParams.update({
                "text.usetex":          True,
                "text.latex.preamble":  r"\usepackage{amsmath}\usepackage{amssymb}",
                "font.family":          "serif",
                "font.serif":           ["Computer Modern Roman"],
            })
        except RuntimeError as e:
            warnings.warn(
                f"LaTeX not available ({e}). "
                "Falling back to mathtext. Set USE_LATEX=False to suppress this warning.",
                UserWarning
            )
            latex = False

    if not latex:
        mpl.rcParams.update({
            "text.usetex":   False,
            "font.family":   "serif",
            "mathtext.fontset": "cm",
        })

    # Common style settings
    mpl.rcParams.update({
        "axes.labelsize":    13,
        "axes.titlesize":    12,
        "axes.linewidth":    1.0,
        "axes.spines.top":   False,
        "axes.spines.right": False,

        "xtick.labelsize":   11,
        "ytick.labelsize":   11,
        "xtick.direction":   "in",
        "ytick.direction":   "in",
        "xtick.major.size":  4,
        "ytick.major.size":  4,

        "lines.linewidth":   1.8,

        "legend.fontsize":   10,
        "legend.framealpha": 0.85,
        "legend.edgecolor":  "0.8",

        "figure.dpi":        120,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",

        "axes.grid":         False,
    })


def _check_latex():
    import shutil
    if shutil.which("latex") is None:
        raise RuntimeError("'latex' binary not found on PATH")




LBL_OMEGA       = r"$\omega$ (units of $t$)"
LBL_OMEGA_SHORT = r"$\omega$"
LBL_AKW         = r"$A(k,\omega)$"
LBL_AII         = r"$A_{ii}(\omega)$"
LBL_AIJW        = r"$A_{i,i+1}(\omega)$"
LBL_SW          = r"$\sum_i |A_{mi}|^2$"
LBL_POLE        = r"Pole position $\omega$ (units of $t$)"
LBL_ETA         = r"$\eta$"


def model_title_str(cfg) -> str:
    m  = cfg.model
    gf = cfg.gf
    k  = cfg.ssvqe.K_PM

    if m.model == "hubbard":
        param = rf"$U/t = {m.U}$"
    else:
        param = rf"$J/t = {m.J:.3f}$"

    return (
        rf"{m.model.upper()}   $L={m.L}$,  $t={m.t}$,  {param},  "
        rf"$({m.N_UP}{{\uparrow}}+{m.N_DN}{{\downarrow}})$,  "
        rf"{LBL_ETA}$={gf.ETA}$,  $K={k}$,  PBC"
    )
