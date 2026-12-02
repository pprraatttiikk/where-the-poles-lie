

import numpy as np
import time
import json
import os
from copy import deepcopy
from dataclasses import replace

from config import Config, ModelConfig, SSVQEConfig


def run_single(cfg: Config, verbose: bool = False) -> dict:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from benchmark.ed import run_ed_all_sectors, build_ed_gf
    from models.hubbard import build_sector_matrix, build_hubbard_pauli
    from models.tj import build_tj_sector_matrix
    from solvers.vqe import run_vqe
    from solvers.ssvqe import run_ssvqe
    from greens.amplitudes import compute_transition_amplitudes
    from greens.lehmann import build_frequency_grid, lehmann_gf, gf_to_momentum, spectral_function
    from basis.fermion import sector_pl_indices, embed
    from analysis.metrics import sum_rule_check, peak_comparison

    m   = cfg.model
    t0  = time.perf_counter()

    if verbose:
        cfg.summary()

    # ED reference (benchmark only)
    ed = run_ed_all_sectors(cfg)
    E0_ed = ed["N"]["energies"][0]
    omega = build_frequency_grid(cfg)
    A_k_ed, _, _ = build_ed_gf(cfg, omega, ed)

    # Build Hamiltonian for variational runs
    if m.model == "tj":
        H_pl_N,   _, _, B_N,   E_N_ed,   _ = build_tj_sector_matrix(m.L, m.t, m.J, m.N_UP,   m.N_DN)
        H_pl_Nm1, _, _, B_Nm1, E_Nm1_ed, _ = build_tj_sector_matrix(m.L, m.t, m.J, m.N_UP-1, m.N_DN)
        H_pl_Np1, _, _, B_Np1, E_Np1_ed, _ = build_tj_sector_matrix(m.L, m.t, m.J, m.N_UP+1, m.N_DN)
    else:
        H_pl_N,   _, _, B_N,   E_N_ed,   _ = build_sector_matrix(m.L, m.t, m.U, m.N_UP,   m.N_DN)
        H_pl_Nm1, _, _, B_Nm1, E_Nm1_ed, _ = build_sector_matrix(m.L, m.t, m.U, m.N_UP-1, m.N_DN)
        H_pl_Np1, _, _, B_Np1, E_Np1_ed, _ = build_sector_matrix(m.L, m.t, m.U, m.N_UP+1, m.N_DN)

    # Step 1: VQE ground state
    E0_vqe, psi0, vqe_info = run_vqe(H_pl_N, cfg, m.N_UP, m.N_DN, verbose=verbose)

    # Steps 2+3: SSVQE N±1 sectors
    k_m1 = min(cfg.ssvqe.K_PM, len(E_Nm1_ed))
    k_p1 = min(cfg.ssvqe.K_PM, len(E_Np1_ed))

    E_m1, psis_Nm1, _ = run_ssvqe(H_pl_Nm1, cfg, m.N_UP-1, m.N_DN,
                                    k=k_m1, seed=cfg.seed+10, verbose=verbose)
    E_p1, psis_Np1, _ = run_ssvqe(H_pl_Np1, cfg, m.N_UP+1, m.N_DN,
                                    k=k_p1, seed=cfg.seed+20, verbose=verbose)

    # Steps 4-7: Green's function
    A_hole, A_part = compute_transition_amplitudes(psi0, psis_Nm1, psis_Np1, m.L)
    G_site  = lehmann_gf(omega, E0_vqe, E_m1, E_p1, A_hole, A_part, cfg.gf.ETA)
    G_k     = gf_to_momentum(G_site, m.L)
    A_k_vqe = spectral_function(G_k)

    # Metrics (post-hoc only)
    sr_vqe = sum_rule_check(omega, A_k_vqe, label="VQE+SSVQE")
    peaks  = peak_comparison(omega, A_k_vqe, A_k_ed, m.L)

    total_time = time.perf_counter() - t0

    return {
        "params": {
            "model":  m.model, "L": m.L, "t": m.t,
            "U":      m.U if m.model == "hubbard" else None,
            "J":      m.J if m.model == "tj" else None,
            "K_PM":   cfg.ssvqe.K_PM,
            "K_Nm1":  k_m1,
            "K_Np1":  k_p1,
            "N_UP":   m.N_UP, "N_DN": m.N_DN,
        },
        "metrics": {
            "E0_vqe":       E0_vqe,
            "E0_ed":        E0_ed,
            "dE0":          abs(E0_vqe - E0_ed),
            "sum_rule_mean": float(sr_vqe.mean()),
            "sum_rule_min":  float(sr_vqe.min()),
            "peak_errors":  {ki: float(v["dh"]) for ki, v in peaks.items()
                              if not np.isnan(v.get("dh", float('nan')))},
            "total_time":   total_time,
        },
        "data": {
            "omega":    omega,
            "A_k_vqe":  A_k_vqe,
            "A_k_ed":   A_k_ed,
            "G_site":   G_site,
            "E_m1":     E_m1,
            "E_p1":     E_p1,
            "A_hole":   A_hole,
            "A_part":   A_part,
            "A_hole_ed": compute_transition_amplitudes(
                            embed(ed["N"]["vectors"][:,0], ed["N"]["B_pl"], m.nq),
                            [embed(ed["Nm1"]["vectors"][:,i], ed["Nm1"]["B_pl"], m.nq)
                             for i in range(len(ed["Nm1"]["energies"]))],
                            [embed(ed["Np1"]["vectors"][:,i], ed["Np1"]["B_pl"], m.nq)
                             for i in range(len(ed["Np1"]["energies"]))],
                            m.L)[0],
        },
    }


# Sweep functions

def sweep_U(base_cfg: Config, U_values: list, verbose: bool = False) -> list:
    results = []
    for U in U_values:
        print(f"\n{'='*50}")
        print(f"Sweep: U = {U}")
        cfg = deepcopy(base_cfg)
        cfg.model.U = U
        r = run_single(cfg, verbose=verbose)
        results.append(r)
        print(f"  E0: VQE={r['metrics']['E0_vqe']:+.6f}  "
              f"ED={r['metrics']['E0_ed']:+.6f}  "
              f"Δ={r['metrics']['dE0']:.2e}")
    return results


def sweep_J(base_cfg: Config, J_values: list, verbose: bool = False) -> list:
    results = []
    for J in J_values:
        print(f"\n{'='*50}")
        print(f"Sweep: J = {J:.3f}")
        cfg = deepcopy(base_cfg)
        cfg.model.J = J
        r = run_single(cfg, verbose=verbose)
        results.append(r)
        print(f"  E0: Δ={r['metrics']['dE0']:.2e}  "
              f"Sum rule: {r['metrics']['sum_rule_mean']:.3f}")
    return results


def sweep_K_PM(base_cfg: Config, K_values: list, verbose: bool = False) -> list:
    results = []
    for K in K_values:
        print(f"\n{'='*50}")
        print(f"Sweep: K_PM = {K}")
        cfg = deepcopy(base_cfg)
        cfg.ssvqe.K_PM = K
        r = run_single(cfg, verbose=verbose)
        results.append(r)
        print(f"  Sum rule: {r['metrics']['sum_rule_mean']:.4f}  "
              f"({r['metrics']['sum_rule_min']:.4f} min)")
    return results


def sweep_L(base_cfg: Config, L_values: list,
            n_electrons_fn=None, verbose: bool = False) -> list:
    if n_electrons_fn is None:
        n_electrons_fn = lambda L: (L // 2, L // 2)

    results = []
    for L in L_values:
        print(f"\n{'='*50}")
        print(f"Sweep: L = {L}")
        cfg = deepcopy(base_cfg)
        cfg.model.L = L
        cfg.model.N_UP, cfg.model.N_DN = n_electrons_fn(L)
        cfg.circuit.N_LAYERS_VQE   = max(4, 2 + L)
        cfg.circuit.N_LAYERS_SSVQE = max(4, 2 + L)
        r = run_single(cfg, verbose=verbose)
        results.append(r)
        print(f"  L={L}: Δ={r['metrics']['dE0']:.2e}  "
              f"time={r['metrics']['total_time']:.1f}s")
    return results


def sweep_seeds(base_cfg: Config, n_seeds: int = 5,
                verbose: bool = False) -> dict:
    all_dE0 = []
    all_sr  = []

    for s in range(n_seeds):
        print(f"\nSeed {s+1}/{n_seeds}")
        cfg = deepcopy(base_cfg)
        cfg.seed = s * 137
        r = run_single(cfg, verbose=verbose)
        all_dE0.append(r["metrics"]["dE0"])
        all_sr.append(r["metrics"]["sum_rule_mean"])

    print(f"\n=== Seed statistics (n={n_seeds}) ===")
    print(f"  ΔE₀: {np.mean(all_dE0):.2e} ± {np.std(all_dE0):.2e}")
    print(f"  Sum rule: {np.mean(all_sr):.4f} ± {np.std(all_sr):.4f}")

    return {
        "dE0_mean": np.mean(all_dE0), "dE0_std": np.std(all_dE0),
        "sr_mean":  np.mean(all_sr),  "sr_std":  np.std(all_sr),
    }


def save_results(results: list, path: str):
    out = []
    for r in results:
        out.append({
            "params":  r["params"],
            "metrics": {k: v for k, v in r["metrics"].items()
                        if isinstance(v, (int, float, str, dict))},
        })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results → {path}")
