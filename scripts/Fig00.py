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

A_inter = np.array([[0, 1], [1, 0]])
A_intra = np.array([[1, 0], [0, 1]])

# system mod

eps_values = np.linspace(0, 2, 31) # values of epsilon that we will use to run the system
n_eps = len(eps_values)

Ds_all = np.zeros((len(eps_values), T_nodes, len(t_eval)))
Tau_all = np.full((len(eps_values), T_nodes), len(t_eval))

Dinf_all = np.zeros((len(eps_values), T_nodes))
Threshold_all = np.zeros((len(eps_values), T_nodes))

# reserva
Disimilarity_all = np.zeros((len(eps_values), T_nodes, len(t_eval)))
Dinf_all = np.zeros((len(eps_values), T_nodes))
Threshold_all = np.zeros((len(eps_values), T_nodes))



# -----------------------
# main loop
# -----------------------
for i in range(len(eps_values)):
    eps = eps_values[i]

    # MATRICES de acoplamiento intra-capa
    A_inter_mod = np.array([[0.0, eps],
                    [eps, 0.0]])

    MA = [A_inter.copy(), A_inter.copy()]
    MA_mod  = [A_inter_mod.copy(), A_inter_mod.copy()]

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

# figures phases
figsettings1 = {"xlim":(0,t_span[1]), "ylim":(0,theta_0),
               "xlabel":r"$t$",}

fig,ax = plt.subplots(1, 1)
for n in range(T_nodes):
    ax.plot(sol.t, sol.y[n], label=f"Node {n+1}")
    ax.set(**figsettings1)
    ax.set_ylabel(r"$\theta_n^m(t)$")
    plt.savefig(os.path.join("figures","Fig00","Fig00-1.svg"), dpi=300, bbox_inches='tight')
plt.show()


fig,ax = plt.subplots(1, 1,)
for n in range(T_nodes):
    ax.plot(sol_mod.t, sol_mod.y[n], label=f"Node {n+1}")
    ax.set(**figsettings1)
    ax.set_ylabel(r"$\theta_n^m(t)$")
    plt.savefig(os.path.join("figures","Fig00","Fig00-2.svg"), dpi=300, bbox_inches='tight')
plt.show()

# figures dissimilarity
figsettings2 = {"xlim":(0.01,t_span[1]), "ylim":(0,0.6),
               "xlabel":r"$t$",}

cmap = plt.get_cmap("viridis")
norm_eps = mpl.colors.Normalize(vmin=0, vmax=abs(eps_values.max()-1))
sm = mpl.cm.ScalarMappable(norm=norm_eps, cmap=cmap)

Dmax_layer = np.zeros((n_eps, m_layers))
Tau_layer = np.zeros((n_eps, m_layers))


# fig, ax = plt.subplots(figsize=(9,5))
# for i in range(n_eps//2):

#     M1=(Disimilarity_all[i, 0, :])   
#     color = cmap(norm_eps(abs(eps_values[i]-1)))

#     ax.semilogx(t_eval, M1, color=color, lw=1.4) #The PLOT IS HERE    

#     idx_max = int(np.argmax(M1))
#     t_max,Dmax = float(t_eval[idx_max]), float(M1[idx_max])
#     Tau_layer[i,0],Dmax_layer[i, 0] = t_max,Dmax
#     ax.plot(t_max,Dmax,'o',color=color) 


# ax.text(2.5,0.12,r'$\varepsilon<1$',fontsize=25)
# ax.set(**figsettings2)
# ax.set(ylabel=r"$\overline{{\mathcal{{D}}}}_{1}^{1}(t)$")

# cbar = fig.colorbar(sm, ax=ax)
# cbar.set_label(r"$\big|\varepsilon-1\big|$")
# cbar.ax.tick_params(labelsize=25)

# fig.savefig(os.path.join("figures","Fig00","Fig00-3.svg"), format='svg')
# plt.show()

# fig, ax = plt.subplots(figsize=(9,5))
# for i in range(n_eps//2, n_eps):

#     M1=(Disimilarity_all[i, 0, :])   
#     color = cmap(norm_eps(abs(eps_values[i]-1)))

#     ax.semilogx(t_eval, M1, color=color, lw=1.4) #The PLOT IS HERE    

#     idx_max = int(np.argmax(M1))
#     t_max,Dmax = float(t_eval[idx_max]), float(M1[idx_max])
#     Tau_layer[i,0],Dmax_layer[i, 0] = t_max,Dmax
#     ax.plot(t_max,Dmax,'o',color=color) 


# ax.text(2.5,0.12,r'$\varepsilon>1$',fontsize=25)
# ax.set(**figsettings2)
# ax.set(ylabel=r"$\overline{{\mathcal{{D}}}}_{1}^{1}(t)$")

# cbar = fig.colorbar(sm, ax=ax)
# cbar.set_label(r"$\big|\varepsilon-1\big|$")
# cbar.ax.tick_params(labelsize=25)

# fig.savefig(os.path.join("figures","Fig00","Fig00-4.svg"), format='svg')
# plt.show()



def plot_disimilarity(i_range,text,filename):


    fig, ax = plt.subplots(figsize=(9,5))
    for i in i_range:

        M1=(Disimilarity_all[i, 0, :])   
        color = cmap(norm_eps(abs(eps_values[i]-1)))

        ax.semilogx(t_eval, M1, color=color, lw=1.4) #The PLOT IS HERE   

    ax.text(2.5,0.12,text,fontsize=25)
    ax.set(**figsettings2)
    ax.set(ylabel=r"$\overline{{\mathcal{{D}}}}_{1}^{1}(t)$")

    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label(r"$\big|\varepsilon-1\big|$")
    cbar.ax.tick_params(labelsize=25)

    fig.savefig(os.path.join("figures","Fig00",filename), format='svg')
    plt.show()

plot_disimilarity(range(n_eps//2), r'$\varepsilon<1$', "Fig00-3.svg")
plot_disimilarity(range(n_eps//2, n_eps), r'$\varepsilon>1$', "Fig00-4.svg")

