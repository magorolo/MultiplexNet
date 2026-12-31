import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import os

from matplotlib import rc
rc('font',**{'family':'serif','serif':['Times New Roman']})
rc('text', usetex=True)

plt.rcParams.update({
    "font.size":        30,   # base / fallback
    "xtick.labelsize":  25,   # ticks smaller
    "ytick.labelsize":  25,
    "legend.fontsize":  25,
})

from functions.functions_01 import Disimilarity_all_nodes, kuramotomlayers
from functions.functions_drawing import plot_disimilarity


# -----------------------
# parameters
# -----------------------

# time
t_span = [0.01, 10]
t_eval = 10**np.linspace(np.log10(t_span[0]), np.log10(t_span[1]), 300)

print("running a file")

# system

theta_0 = np.pi / 2 #initial condition

n_nodes=2
m_layers=2
T_nodes = n_nodes * m_layers

A_intra = np.array([[0, 1], [1, 0]]) # inlayer coupling
A_inter = np.array([[0, 1], [1, 0]]) # among-layer coupling

# system mod
eps_values = np.linspace(0, 2, 31) # values of epsilon that we will use to run the system
n_eps = len(eps_values)

Ds_all = np.zeros((len(eps_values), T_nodes, len(t_eval)))
Tau_all = np.full((len(eps_values), T_nodes), len(t_eval))

# reserva
Disimilarity_all = np.zeros((len(eps_values), T_nodes, len(t_eval)))
Dinf_all = np.zeros((len(eps_values), T_nodes))
#Threshold_all = np.zeros((len(eps_values), T_nodes))



# -----------------------
# main loop
# -----------------------
for i,eps in enumerate(eps_values):
    #    eps = eps_values[i]

    # MATRICES de acoplamiento intra-capa
    A_intra_mod = np.array([[0.0, eps],
                    [eps, 0.0]])

    MA = [A_intra.copy(), A_intra.copy(), A_intra.copy()]
    MA_mod  = [A_intra_mod.copy(), A_intra.copy(), A_intra.copy()]

    for n in range(T_nodes):
        # cond. inicial: todo 0 excepto la posición n
        y0 = np.zeros(T_nodes)
        y0[n] = theta_0

        # resolver sistema bias (MAb) y no-bias (MAnb)
        sol = solve_ivp(kuramotomlayers, t_span, y0, t_eval=t_eval, args=(MA, A_inter, m_layers), rtol=1e-7, atol=1e-10)
        sol_mod = solve_ivp(kuramotomlayers, t_span, y0, t_eval=t_eval, args=(MA_mod, A_inter, m_layers), rtol=1e-7, atol=1e-10)

        # calcular D_node, D_by_layer, D_sm
        Disimilarity_all[i, n, :] = Disimilarity_all_nodes(sol, sol_mod, m_layers, n_nodes)

    print(f"Computed eps idx {i} / {len(eps_values)-1}")

Dmax_layer = np.zeros((n_eps, m_layers))
Tau_layer = np.zeros((n_eps, m_layers))

D_max = np.max(Disimilarity_all, axis=2)
D_max_idx = np.argmax(Disimilarity_all, axis=2)
Tau_max = t_eval[D_max_idx]

# # figures phases
# figsettings1 = {"xlim":(0,t_span[1]), "ylim":(0,theta_0),
#                "xlabel":r"$t$",}

# fig,ax = plt.subplots(1, 1)
# for n in range(T_nodes):
#     ax.plot(sol.t, sol.y[n], label=f"Node {n+1}")
#     ax.set(**figsettings1)
#     ax.set_ylabel(r"$\theta_n^m(t)$")
#     plt.savefig(os.path.join("figures","Fig01","Fig01-1.svg"), dpi=300, bbox_inches='tight')
# plt.show()


# fig,ax = plt.subplots(1, 1,)
# for n in range(T_nodes):
#     ax.plot(sol_mod.t, sol_mod.y[n], label=f"Node {n+1}")
#     ax.set(**figsettings1)
#     ax.set_ylabel(r"$\theta_n^m(t)$")
#     plt.savefig(os.path.join("figures","Fig01","Fig01-2.svg"), dpi=300, bbox_inches='tight')
# plt.show()

# figures dissimilarity
figsettings2 = {"xlim":(0.01,t_span[1]), "ylim":(0,0.3),
               "xlabel":r"$t$",}

cmap = plt.get_cmap("coolwarm")
norm_eps = mpl.colors.Normalize(vmin=0, vmax=abs(eps_values.max()))
sm = mpl.cm.ScalarMappable(norm=norm_eps, cmap=cmap)

fig = plt.figure(figsize=(10, 4), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.06])
axes = [fig.add_subplot(gs[i]) for i in range(2)]
cax = fig.add_subplot(gs[2])

plot_disimilarity(axes[0], t_eval, Disimilarity_all, eps_values, 0, 2, sm=sm, settings=figsettings2)
plot_disimilarity(axes[1], t_eval, Disimilarity_all, eps_values, 2, 2, sm=sm, settings=figsettings2,colorbar=True, cbar_ax=cax)

plt.savefig(os.path.join("figures","Fig01","Fig01-3.svg"),transparent=True, dpi=400,)
plt.show()