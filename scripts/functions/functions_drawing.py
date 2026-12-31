import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.patches import Polygon
import os

def plot_disimilarity(ax, t_eval, D, eps_values, n, m, *,
                      sm, eps_range=None, settings=None, label=None,
                      text='', text_xy=(2.5, 0.12), lw=1.4,
                      colorbar=False, cbar_ax=None, cbar_kw=None):
    """Dissimilarity family D_s^m(t; eps) on a caller-supplied axes.

    ax         : target axes (layout is the caller's business)
    t_eval     : (T,) time grid
    D          : (n_eps, NM, T) dissimilarity array
    eps_values : (n_eps,) values of epsilon
    n          : flat index of the perturbed oscillator
    m          : layer label (1-based) used in the ylabel
    sm         : ScalarMappable with the cmap/norm
    eps_range  : indices of eps_values to draw (default: all)
    settings   : dict passed to ax.set (xlim, ylim, xlabel, ...)
    label      : ylabel override
    colorbar   : True -> attach a colorbar to this axes
    cbar_ax    : an axes to use as the colorbar (takes precedence over colorbar=True)
    """
    if eps_range is None:
        eps_range = range(len(eps_values))
    if settings:
        ax.set(**settings)

    for i in eps_range:
        ax.semilogx(t_eval, D[i, n, :], color=sm.to_rgba(eps_values[i]), lw=lw)

    ax.set_ylabel(label if label is not None
                  else rf"$\overline{{\mathcal{{D}}}}^{{{m}}}(t)$")
    if text:
        ax.text(*text_xy, text, fontsize=25)

    cbar = None
    if cbar_ax is not None:
        kw = {"label": r"$\varepsilon$"}
        kw.update(cbar_kw or {})
        cbar = ax.figure.colorbar(sm, cax=cbar_ax, **kw)
    elif colorbar:
        kw = {"label": r"$\varepsilon$", "orientation": "vertical",
              "pad": 0.02, "aspect": 30}
        kw.update(cbar_kw or {})
        cbar = ax.figure.colorbar(sm, ax=ax, **kw)
    return cbar

def draw_multilayer(ax, layers, pos, skew=(0.8, 0.4), gap=0.5,
                    modified=(), node_size=7, lw=1.6):
    """2.5D schematic for an arbitrary multiplex.
    layers   : list of networkx.Graph, same node set in every layer
    pos      : dict node -> (x, y), shared in-plane coordinates
    modified : iterable of (layer_idx, u, v) edges -> dashed crimson
    """
    modified = {(m, frozenset((u, v))) for m, u, v in modified}
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    pad = 0.18
    x0, x1, y0, y1 = min(xs)-pad, max(xs)+pad, min(ys)-pad, max(ys)+pad
    dx, dy = skew
    P = lambda x, y, z: (x + dx*y, z*gap + dy*y)

    for m in range(len(layers)):                       # translucent planes
        quad = [P(x0,y0,m), P(x1,y0,m), P(x1,y1,m), P(x0,y1,m)]
        ax.add_patch(Polygon(quad, closed=True, facecolor="0.93",
                             edgecolor="0.65", lw=1.0, zorder=0))

    for m in range(len(layers)-1):                     # inter-layer links
        for n in layers[m].nodes():
            if n in layers[m+1]:
                (xa,ya), (xb,yb) = P(*pos[n], m), P(*pos[n], m+1)
                ax.plot([xa,xb],[ya,yb], color="0.6", lw=2.0,
                        ls=(0,(2,3)), zorder=1)

    for m, G in enumerate(layers):                     # intra-layer edges
        for u, v in G.edges():
            mod = (m, frozenset((u,v))) in modified
            (xa,ya), (xb,yb) = P(*pos[u], m), P(*pos[v], m)
            ax.plot([xa,xb],[ya,yb], color="crimson" if mod else "k",
                    lw=2.4 if mod else lw,
                    ls=(0,(4,3)) if mod else "-",
                    dash_capstyle="round", zorder=2)
        for n in G.nodes():
            x, y = P(*pos[n], m)
            ax.plot(x, y, "o", ms=node_size, color="k",
                    mfc="white", mew=1.6, zorder=3)

    for m in range(len(layers)):
        x, y = P(x0, y0, m)
        ax.text(x+0.1, y+0.1, rf"$\mathcal{{M}}_{{{m+1}}}$",
                ha="right", va="center", fontsize=15)
    ax.set_aspect("equal"); ax.axis("off")
