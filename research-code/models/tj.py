

import numpy as np
import pennylane as qml
from basis.fermion import sector_pl_indices


def build_tj_sector_matrix(L: int, t: float, J: float,
                           n_up: int, n_dn: int) -> tuple:

    if n_up + n_dn > L:
        raise ValueError(
            f"t-J sector ({n_up}↑,{n_dn}↓) forbidden: "
            f"n_up+n_dn={n_up+n_dn} > L={L} violates no-double-occupancy."
        )
    if n_up < 0 or n_dn < 0:
        raise ValueError(f"Negative electron numbers: n_up={n_up}, n_dn={n_dn}")

    nq = 2 * L
    B_lsb, B_pl = sector_pl_indices(L, n_up, n_dn, model="tj")
    dim = len(B_lsb)
    state_to_idx = {int(B_lsb[i]): i for i in range(dim)}
    H = np.zeros((dim, dim), dtype=float)

    bonds = [(i, (i + 1) % L) for i in range(L)]

    def fermion_sign_pbc(s: int, src: int, dst: int) -> int:
        if src < dst:
            mask = ((1 << dst) - 1) ^ ((1 << (src + 1)) - 1)
            return (-1) ** bin(s & mask).count("1")
        else:
            after_src = s >> (src + 1)
            before_dst = s & ((1 << dst) - 1)
            return (-1) ** (bin(after_src).count("1") + bin(before_dst).count("1"))

    for idx_s, s in enumerate(B_lsb):
        s = int(s)

        for i, j in bonds:
            for (x, y) in [(i, j), (j, i)]:
                for spin in [0, L]:
                    src_orb = y + spin
                    dst_orb = x + spin
                    bsrc = 1 << src_orb
                    bdst = 1 << dst_orb
                    if (s & bsrc) and not (s & bdst):
                        other_orb = (x + L) if spin == 0 else x
                        if s & (1 << other_orb):
                            continue
                        s2 = (s ^ bsrc) | bdst
                        if s2 in state_to_idx:
                            sign = fermion_sign_pbc(s, src_orb, dst_orb)
                            H[idx_s, state_to_idx[s2]] += -t * sign

            ni  = int((s >> i) & 1) + int((s >> (i + L)) & 1)
            nj  = int((s >> j) & 1) + int((s >> (j + L)) & 1)
            szi = 0.5 * (int((s >> i) & 1) - int((s >> (i + L)) & 1))
            szj = 0.5 * (int((s >> j) & 1) - int((s >> (j + L)) & 1))
            H[idx_s, idx_s] += J * (szi * szj - ni * nj / 4.0)

            bi_up = 1 << i
            bi_dn = 1 << (i + L)
            bj_up = 1 << j
            bj_dn = 1 << (j + L)

            if (s & bi_up) and (s & bj_dn) and not (s & bi_dn) and not (s & bj_up):
                s2 = (s ^ bi_up ^ bj_dn) | bi_dn | bj_up
                if s2 in state_to_idx:
                    sign1 = fermion_sign_pbc(s, i, i + L)
                    s_int2 = (s & ~(1 << i)) | (1 << (i + L))
                    sign2 = fermion_sign_pbc(s_int2, j + L, j)
                    H[idx_s, state_to_idx[s2]] += J / 2.0 * sign1 * sign2

            if (s & bj_up) and (s & bi_dn) and not (s & bj_dn) and not (s & bi_up):
                s2 = (s ^ bj_up ^ bi_dn) | bj_dn | bi_up
                if s2 in state_to_idx:
                    sign1 = fermion_sign_pbc(s, j, j + L)
                    s_int2 = (s & ~(1 << j)) | (1 << (j + L))
                    sign2 = fermion_sign_pbc(s_int2, i + L, i)
                    H[idx_s, state_to_idx[s2]] += J / 2.0 * sign1 * sign2

    H = np.tril(H) + np.tril(H).T - np.diag(np.diag(H))

    ev, vec = np.linalg.eigh(H)
    idx = np.argsort(ev)

    H_full_embed = np.zeros((1 << nq, 1 << nq), dtype=float)
    for r, ri in enumerate(B_pl):
        for c, ci in enumerate(B_pl):
            H_full_embed[ri, ci] = H[r, c]
    H_pl = qml.Hermitian(H_full_embed, wires=list(range(nq)))

    return H_pl, H, B_lsb, B_pl, ev[idx], vec[:, idx]


def tj_params_from_hubbard(t: float, U: float) -> float:
    assert U > 0, "U must be positive for t-J mapping"
    return 4 * t**2 / U


def build_tj_all_sectors(L: int, t: float, J: float,
                         N_UP: int, N_DN: int) -> dict:
    sectors = {}
    for label, nu, nd in [("N", N_UP, N_DN),
                          ("Nm1", N_UP - 1, N_DN),
                          ("Np1", N_UP + 1, N_DN)]:
        if nu < 0 or nd < 0 or nu + nd > L:
            sectors[label] = None
            continue
        sectors[label] = build_tj_sector_matrix(L, t, J, nu, nd)
    return sectors
