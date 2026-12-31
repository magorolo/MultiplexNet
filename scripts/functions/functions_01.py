import numpy as np
from scipy.integrate import solve_ivp
from scipy import stats
import matplotlib.pyplot as plt

# -----------------------
# utilidades (angular wrap, Ds_all_variants, kuramoto vectorizado, tau robusto, order param)
# -----------------------

def angular_wrap(diff):
    return (diff + np.pi) % (2*np.pi) - np.pi

def Disimilarity_all_nodes(sol_ref, sol_pert, mu, N):
    """
    Devuelve D_sm(t): array (T,) que corresponde a
    D_s^m(t) = (1/pi) * sum_{mu,ell} d( theta_ell^mu - theta_ell^{mu,*} )
    para la pareja de soluciones sol_ref/sol_pert (una perturbación concreta).
    """
    assert sol_ref.y.shape == sol_pert.y.shape
    total, T = sol_ref.y.shape
    assert total == mu * N

    # delta shape: (mu*N, T)
    delta = sol_pert.y - sol_ref.y
    # wrapped difference en (-pi, pi]
    delta_wrapped = np.angle(np.exp(1j * delta))
    d_abs = np.abs(delta_wrapped)   # (mu*N, T)
    d_resh = d_abs.reshape((mu, N, T))

    D_global = (1.0 / np.pi) * np.sum(d_resh, axis=(0,1))  # (T,)
    return D_global


def kuramotomlayers(t, theta_flat, A_list, A_inter, mu):
    """
    Vectorized Kuramoto for multiplex.
    theta_flat: length mu*N
    A_list: list of mu matrices (N,N)
    A_inter: among-layer coupling
    """
    N = len(theta_flat) // mu
    theta = theta_flat.reshape((mu, N))   # (mu, N)
    dtheta = np.zeros_like(theta)

    # intralayer
    for m in range(mu):
        th = theta[m]   # (N,)
        # S[i,j] = sin(theta_j - theta_i) -> shape (N,N) where row i corresponds to sin(theta_j - theta_i)
        S = np.sin(th[None, :] - th[:, None])  # (N, N)
        intralayer = np.sum(A_list[m] * S, axis=1)  # sum over j -> (N,)
        dtheta[m] += intralayer

    # interlayer (nodewise)
    for m in range(mu):
        inter = np.zeros(N)
        for n in range(mu):
            if n == m:
                continue
            inter += A_inter[m, n] * np.sin(theta[n] - theta[m])  # vector over nodes
        dtheta[m] += inter

    return dtheta.flatten()
