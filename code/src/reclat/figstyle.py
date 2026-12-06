"""Canonical figure style for the project.

This reproduces the matplotlib configuration in ``helpers/figures_notebook.ipynb``,
which is the agreed house style for every paper figure: LaTeX text (``text.usetex``),
9 pt type, the red/grey palette, a light grid drawn behind the data, a boxed frame,
thin black mark edges, and tight PDF export. Any new figure script should
``from reclat.figstyle import *`` and build on these helpers rather than setting its
own rcParams, so all figures stay visually consistent with the notebook.

Usage::

    from reclat.figstyle import apply, PALETTE, grid, finish, save
    apply()                                   # once, before creating figures
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(x, y, color=PALETTE['red'], edgecolor='black', linewidth=1.5, zorder=3)
    grid(ax); finish(ax, legend_loc='upper right')
    save(fig, path)                           # bbox_inches tight, pad 0.01

LaTeX is the text engine, so any literal passed to a label/title must be LaTeX-safe.
Use :func:`tex` to escape plain strings (percent signs, underscores, en dashes,
arrows, <=/>=) that are not already inside ``$...$``.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# --- the notebook's parameters, verbatim ---
FONT_SIZE = 9
FIGSIZE = [4 * 0.9, 3 * 0.9]   # [3.6, 2.7], the notebook default

PARAMS = {
    'axes.labelsize': FONT_SIZE,
    'axes.linewidth': 1,
    'font.size': FONT_SIZE,
    'legend.fontsize': FONT_SIZE - 2,
    'xtick.labelsize': FONT_SIZE,
    'xtick.major.size': 2,
    'ytick.labelsize': FONT_SIZE,
    'ytick.major.size': 2,
    'text.usetex': True,
    'figure.figsize': FIGSIZE,
    'pdf.fonttype': 42,          # editable/embeddable text in the PDF
}

# The notebook's palette. Primary first (used for the focal / vulnerable case),
# then the supporting hues it reuses across its plots.
PALETTE = {
    'red': '#B85450',        # primary / focal (the vulnerable case)
    'red_light': '#EA6B66',  # secondary red (bars, highlights)
    'grey': '#666666',       # neutral third series
    'green': '#82B366',
    'blue': '#6C8EBF',
    'blue_light': '#7EA6E0',
    'blue_pale': '#DAE8FC',
}
# ordered list for cycling categorical series, focal colour first
CYCLE = [PALETTE['red'], PALETTE['blue'], PALETTE['green'], PALETTE['grey'],
         PALETTE['red_light'], PALETTE['blue_light']]

_TEX_REPL = [
    ('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'),
    ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'),
    ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}'),
    ('≤', r'$\leq$'), ('≥', r'$\geq$'), ('–', '--'), ('—', '---'),
    ('→', r'$\rightarrow$'), ('×', r'$\times$'),
]


def tex(s):
    """Escape a plain string so it renders under ``text.usetex``.

    Only for literals with no intentional math. Do not pass strings that already
    contain ``$...$`` math (they are returned unchanged if they do).
    """
    if '$' in s:
        return s
    for a, b in _TEX_REPL:
        s = s.replace(a, b)
    return s


def apply():
    """Install the house style. Call once before building any figure."""
    plt.rcParams.update(PARAMS)


def grid(ax, axis='both'):
    """Light grid drawn behind the data, matching the notebook."""
    ax.set_axisbelow(True)
    ax.grid(alpha=0.35, linewidth=1, zorder=0, axis=axis)


def finish(ax, legend_loc=None, box=True):
    """Common finishing touches: boxed frame and a thin-framed legend."""
    for sp in ax.spines.values():
        sp.set_visible(box)
    if legend_loc is not None:
        leg = ax.legend(loc=legend_loc)
        leg.get_frame().set_linewidth(0.5)
        return leg
    return None


def save(fig, path):
    """Export exactly as the notebook does: PDF, tight bbox, 0.01 in padding.

    Writes a matching ``.png`` (220 dpi) beside the PDF for quick viewing when the
    path ends in ``.pdf``.
    """
    fig.savefig(path, format='pdf', bbox_inches='tight', pad_inches=0.01)
    if str(path).endswith('.pdf'):
        png = str(path)[:-4] + '.png'
        fig.savefig(png, format='png', dpi=220, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
