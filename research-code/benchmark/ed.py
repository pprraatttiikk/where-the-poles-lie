

import numpy as np
from config import Config
from basis.fermion import sector_pl_indices, embed
from greens.amplitudes import compute_transition_amplitudes
from greens.lehmann import lehmann_gf, gf_to_momentum, spectral_function


def _build_one_sector(m, nu: int, nd: int) -> dict:
    if nu < 0 or nd < 0:
        return None
    if m.model == "tj" and (nu + nd) > m.L:
        return None
    if m.model == "tj":
        from models.tj import build_tj_sector_matrix
        _, Hs, B_lsb, B_pl, ev, vec = build_tj_sector_matrix(
            m.L, m.t, m.J, nu, nd)
    else:
        from models.hubbard import build_sector_matrix
        _, Hs, B_lsb, B_pl, ev, vec = build_sector_matrix(
            m.L, m.t, m.U, nu, nd)
    return {"H_sector": Hs, "B_lsb": B_lsb, "B_pl": B_pl,
            "energies": ev, "vectors": vec,
            "n_up": nu, "n_dn": nd}


def run_ed_all_sectors(cfg: Config) -> dict:

    m = cfg.model

    print(m.symmetry_summary())

    # Ground state
    N = _build_one_sector(m, m.N_UP, m.N_DN)

    # N-1 sectors
    nm1_pairs = m.nm1_sectors()
    Nm1 = _build_one_sector(m, *nm1_pairs[0])

    if len(nm1_pairs) == 1:
        Nm1b = Nm1
        sec = (m.N_UP, m.N_DN - 1)
        reused = nm1_pairs[0] != sec
        tag = f"spin-mirror of {nm1_pairs[0]}" if reused else "same sector"
        print(f"  [N-1]  ({nm1_pairs[0][0]}↑,{nm1_pairs[0][1]}↓) computed  |  "
              f"secondary ({sec[0]}↑,{sec[1]}↓) reused ({tag})")
    else:
        Nm1b = _build_one_sector(m, *nm1_pairs[1])
        print(f"  [N-1]  ({nm1_pairs[0][0]}↑,{nm1_pairs[0][1]}↓) computed")
        print(f"  [N-1b] ({nm1_pairs[1][0]}↑,{nm1_pairs[1][1]}↓) computed (distinct sector)")

    # N+1 sectors
    np1_pairs = m.np1_sectors()

    if not np1_pairs:
        Np1 = Np1b = None
        print(f"  [N+1]  FORBIDDEN — t-J Mott gap (particle branch = 0)")
    else:
        Np1 = _build_one_sector(m, *np1_pairs[0])
        if len(np1_pairs) == 1:
            Np1b = Np1
            sec = (m.N_UP, m.N_DN + 1)
            reused = np1_pairs[0] != sec
            tag = f"spin-mirror of {np1_pairs[0]}" if reused else "same sector"
            print(f"  [N+1]  ({np1_pairs[0][0]}↑,{np1_pairs[0][1]}↓) computed  |  "
                  f"secondary ({sec[0]}↑,{sec[1]}↓) reused ({tag})")
        else:
            Np1b = _build_one_sector(m, *np1_pairs[1])
            print(f"  [N+1]  ({np1_pairs[0][0]}↑,{np1_pairs[0][1]}↓) computed")
            print(f"  [N+1b] ({np1_pairs[1][0]}↑,{np1_pairs[1][1]}↓) computed (distinct sector)")

    return {
        "N":              N,
        "Nm1":            Nm1,
        "Nm1b":           Nm1b,
        "Np1":            Np1,
        "Np1b":           Np1b,
        "spin_symmetric": m.spin_symmetric,
        "np1_forbidden":  m.np1_forbidden,
    }

    m = cfg.model

    # Ground state sector
    N = _build_one_sector(m, m.N_UP, m.N_DN)

    # N-1 sectors
    nm1_pairs = m.nm1_sectors()
    Nm1  = _build_one_sector(m, *nm1_pairs[0])
    if m.spin_symmetric:
        Nm1b = Nm1
        print(f"  [Nm1]  ({nm1_pairs[0][0]}↑,{nm1_pairs[0][1]}↓)  computed")
        print(f"  [Nm1b] ({m.N_UP},{m.N_DN-1}) = spin-flip of Nm1  ← reused (symmetry)")
    else:
        Nm1b = _build_one_sector(m, *nm1_pairs[1]) if len(nm1_pairs) > 1 else Nm1
        print(f"  [Nm1]  ({nm1_pairs[0][0]}↑,{nm1_pairs[0][1]}↓)  computed")
        if len(nm1_pairs) > 1:
            print(f"  [Nm1b] ({nm1_pairs[1][0]}↑,{nm1_pairs[1][1]}↓)  computed (asymmetric)")

    # N+1 sectors
    np1_pairs = m.np1_sectors()
    if not np1_pairs:
        Np1 = Np1b = None
        print(f"  [Np1]  FORBIDDEN — t-J Mott gap (particle branch = 0)")
    else:
        Np1 = _build_one_sector(m, *np1_pairs[0])
        if m.spin_symmetric:
            Np1b = Np1
            print(f"  [Np1]  ({np1_pairs[0][0]}↑,{np1_pairs[0][1]}↓)  computed")
            print(f"  [Np1b] ({m.N_UP},{m.N_DN+1}) = spin-flip of Np1  ← reused (symmetry)")
        else:
            Np1b = _build_one_sector(m, *np1_pairs[1]) if len(np1_pairs) > 1 else Np1
            print(f"  [Np1]  ({np1_pairs[0][0]}↑,{np1_pairs[0][1]}↓)  computed")
            if len(np1_pairs) > 1:
                print(f"  [Np1b] ({np1_pairs[1][0]}↑,{np1_pairs[1][1]}↓)  computed (asymmetric)")

    return {
        "N":              N,
        "Nm1":            Nm1,
        "Nm1b":           Nm1b,
        "Np1":            Np1,
        "Np1b":           Np1b,
        "spin_symmetric": m.spin_symmetric,
        "np1_forbidden":  m.np1_forbidden,
    }


def build_ed_gf(cfg: Config, omega: np.ndarray, ed_sectors: dict) -> tuple:
    m   = cfg.model
    nq  = m.nq
    eta = cfg.gf.ETA

    N    = ed_sectors["N"]
    Nm1  = ed_sectors["Nm1"]
    Nm1b = ed_sectors["Nm1b"]
    Np1  = ed_sectors["Np1"]
    Np1b = ed_sectors["Np1b"]
    sym  = ed_sectors["spin_symmetric"]

    E0   = N["energies"][0]
    psi0 = embed(N["vectors"][:, 0], N["B_pl"], nq)

    # Hole branch
    psis_Nm1 = [embed(Nm1["vectors"][:, i], Nm1["B_pl"], nq)
                for i in range(len(Nm1["energies"]))]
    A_hole, _ = compute_transition_amplitudes(psi0, psis_Nm1, [], m.L)
    E_hole     = Nm1["energies"]

    if sym:
        psis_Nm1b, E_holeb = [], np.array([])
    else:
        psis_Nm1b = [embed(Nm1b["vectors"][:, i], Nm1b["B_pl"], nq)
                     for i in range(len(Nm1b["energies"]))]
        _, A_hole2 = compute_transition_amplitudes(psi0, psis_Nm1b, [], m.L)
        E_holeb = Nm1b["energies"]

    # Particle branch
    if Np1 is None:
        psis_Np1, E_part = [], np.array([])
        A_part = np.zeros((0, nq))
    else:
        psis_Np1 = [embed(Np1["vectors"][:, i], Np1["B_pl"], nq)
                    for i in range(len(Np1["energies"]))]
        _, A_part = compute_transition_amplitudes(psi0, [], psis_Np1, m.L)
        E_part    = Np1["energies"]

    A_hole, A_part = compute_transition_amplitudes(psi0, psis_Nm1, psis_Np1, m.L)

    G_site = lehmann_gf(omega, E0, E_hole, E_part, A_hole, A_part, eta)
    G_k    = gf_to_momentum(G_site, m.L)
    A_k    = spectral_function(G_k)

    return A_k, G_k, E0


def print_ed_summary(cfg: Config, ed_sectors: dict):
    m   = cfg.model
    N   = ed_sectors["N"]
    Nm1 = ed_sectors["Nm1"]
    Np1 = ed_sectors["Np1"]
    sym = ed_sectors["spin_symmetric"]
    k   = cfg.ssvqe.K_PM

    print(f"\n=== ED Reference  ({m.model.upper()}  L={m.L}) ===")
    print(f"  Ground state E₀ = {N['energies'][0]:+.8f} Ha")
    print(f"  N   sector  dim: {len(N['energies'])}")
    if sym:
        print(f"  Spin-symmetric filling ({m.N_UP}↑={m.N_DN}↓) — "
              f"N±1 secondary sectors reused by symmetry (saves ~50% compute)")
    if Nm1 is not None:
        print(f"  N-1 sector  dim={len(Nm1['energies'])}  "
              f"first {min(k,len(Nm1['energies']))}: "
              f"{Nm1['energies'][:k].round(6).tolist()}")
    if Np1 is not None:
        print(f"  N+1 sector  dim={len(Np1['energies'])}  "
              f"first {min(k,len(Np1['energies']))}: "
              f"{Np1['energies'][:k].round(6).tolist()}")
    else:
        print(f"  N+1 sector  FORBIDDEN (t-J Mott gap — particle branch = 0)")
    if Nm1 is not None:
        print(f"  Charge gap (removal):  "
              f"{Nm1['energies'][0] - N['energies'][0]:+.4f} Ha")
    if Np1 is not None:
        print(f"  Charge gap (addition): "
              f"{Np1['energies'][0] - N['energies'][0]:+.4f} Ha")
