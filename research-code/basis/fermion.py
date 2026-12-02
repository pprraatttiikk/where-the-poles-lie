
import numpy as np
from itertools import combinations


# Bit helpers

def popcount(x: int) -> int:
    return bin(int(x)).count("1")

def to_pl(idx: int, nq: int) -> int:
    out = 0
    for k in range(nq):
        if (idx >> k) & 1:
            out |= 1 << (nq - 1 - k)
    return out


# Sector basis

def sector_states_lsb(L: int, n_up: int, n_dn: int) -> np.ndarray:
    up = [sum(1 << i for i in c) for c in combinations(range(L), n_up)]
    dn = [sum(1 << (i + L) for i in c) for c in combinations(range(L), n_dn)]
    return np.array([u | d for u in up for d in dn], dtype=np.int64)


def no_double_occupancy(state: int, L: int) -> bool:
    up_bits = state & ((1 << L) - 1)
    dn_bits = (state >> L) & ((1 << L) - 1)
    return (up_bits & dn_bits) == 0


def tj_sector_states_lsb(L: int, n_up: int, n_dn: int) -> np.ndarray:
    all_states = sector_states_lsb(L, n_up, n_dn)
    mask = np.array([no_double_occupancy(int(s), L) for s in all_states])
    projected = all_states[mask]
    assert len(projected) > 0, \
        f"Empty t-J basis for L={L}, n_up={n_up}, n_dn={n_dn}. Check n_up+n_dn <= L."
    return projected


def sector_pl_indices(L: int, n_up: int, n_dn: int,
                      model: str = "hubbard") -> tuple:
    nq = 2 * L
    if model == "tj":
        B_lsb = tj_sector_states_lsb(L, n_up, n_dn)
    else:
        B_lsb = sector_states_lsb(L, n_up, n_dn)
    B_pl = np.array([to_pl(int(s), nq) for s in B_lsb], dtype=int)
    return B_lsb, B_pl


def embed(vec: np.ndarray, B_pl: np.ndarray, nq: int) -> np.ndarray:
    out = np.zeros(1 << nq, dtype=complex)
    out[B_pl] = np.asarray(vec, complex).ravel()
    return out


def sector_dim(L: int, n_up: int, n_dn: int, model: str = "hubbard") -> int:
    if model == "tj":
        return len(tj_sector_states_lsb(L, n_up, n_dn))
    return len(sector_states_lsb(L, n_up, n_dn))


# Jordan-Wigner operators

def annihilation_matrix(orb: int, nq: int) -> np.ndarray:
    dim = 1 << nq
    C = np.zeros((dim, dim), dtype=complex)
    for s in range(dim):
        if not ((s >> orb) & 1):
            continue
        s2   = s & ~(1 << orb)
        sign = (-1) ** popcount(s & ((1 << orb) - 1))
        C[s2, s] = sign
    perm = np.array([to_pl(i, nq) for i in range(dim)], dtype=int)
    return C[np.ix_(perm, perm)]


def build_all_annihilation(L: int) -> list:
    nq = 2 * L
    return [annihilation_matrix(orb, nq) for orb in range(2 * L)]
