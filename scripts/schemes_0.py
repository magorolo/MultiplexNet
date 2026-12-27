import numpy as np, networkx as nx
import matplotlib.pyplot as plt
import os

from functions.functions_drawing import draw_multilayer


# e.g. a Barabasi-Albert multiplex
G = nx.Graph()
G.add_edges_from([(0, 1)])
pos = {0: (0, 0), 1: (1, 0)}

#pos = nx.spring_layout(G, seed=1)          # seed -> identical in both panels
fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
draw_multilayer(axes[0], [G, G, G], pos)
draw_multilayer(axes[1], [G, G, G], pos, modified=[(2, 1, 0), (1, 0, 1)])

plt.show()


#plt.rcParams["svg.fonttype"] = "none"     # keep text as text, editable in Inkscape
#scheme_name=os.path.join("figures","Fig00","scheme.svg")
#fig.savefig(scheme_name, bbox_inches="tight", transparent=True)
