from matplotlib.patches import Polygon
import os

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
