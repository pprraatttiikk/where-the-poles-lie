
import numpy as np
from config import Config


def build_frequency_grid(cfg: Config) -> np.ndarray:
    gf = cfg.gf
    return np.linspace(gf.OMEGA_MIN, gf.OMEGA_MAX, gf.OMEGA_PTS)


def lehmann_gf(omega: np.ndarray,
               E0: float,
               E_hole: np.ndarray,
               E_part: np.ndarray,
               A_hole: np.ndarray,
               A_part: np.ndarray,
               eta: float) -> np.ndarray:

    nop = A_hole.shape[1]
    G   = np.zeros((nop, nop, len(omega)), dtype=complex)

    for m, Em in enumerate(E_hole):
        pole = omega + (Em - E0) + 1j * eta
        for i in range(nop):
            for j in range(nop):
                G[i, j, :] += A_hole[m, i].conj() * A_hole[m, j] / pole

    if len(E_part) > 0 and A_part.shape[0] > 0:
        for p, Ep in enumerate(E_part):
            pole = omega - (Ep - E0) + 1j * eta
            for i in range(nop):
                for j in range(nop):
                    G[i, j, :] += A_part[p, i] * A_part[p, j].conj() / pole

    return G


def gf_to_momentum(G_site: np.ndarray, L: int) -> np.ndarray:
    n_omega = G_site.shape[2]
    G_k = np.zeros((L, n_omega), dtype=complex)

    for ki in range(L):
        kval = 2 * np.pi * ki / L
        for i in range(L):
            for j in range(L):
                phase = np.exp(1j * kval * (i - j))
                G_k[ki, :] += phase * (G_site[i,     j,   :] +
                                        G_site[L+i,   L+j, :])
        G_k[ki, :] /= (2 * L)

    return G_k


def spectral_function(G_k: np.ndarray) -> np.ndarray:
    return -np.imag(G_k) / np.pi
