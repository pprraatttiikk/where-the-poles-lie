
import numpy as np
import time
from scipy.optimize import minimize
import pennylane as qml

from config import Config


def _ansatz_api(model: str):
    if model == "tj":
        from circuits.tj_ansatz import (
            n_params as _n_params,
            make_energy_qnode as _make_energy_qnode,
            make_state_qnode as _make_state_qnode,
            get_reference_states as _get_reference_states,
        )
    else:
        from circuits.ansatz import (
            n_params as _n_params,
            make_energy_qnode as _make_energy_qnode,
            make_state_qnode as _make_state_qnode,
            get_reference_states as _get_reference_states,
        )
    return _n_params, _make_energy_qnode, _make_state_qnode, _get_reference_states



def run_ssvqe(H_pl, cfg: Config, n_up: int, n_dn: int,
              k: int = None, seed: int = None,
              verbose: bool = True) -> tuple:
    seed  = seed if seed is not None else cfg.seed
    k_req = k if k is not None else cfg.ssvqe.K_PM
    L     = cfg.model.L
    nl    = cfg.circuit.N_LAYERS_SSVQE
    scfg  = cfg.ssvqe
    model = cfg.model.model
    n_params, make_energy_qnode, make_state_qnode, get_reference_states = _ansatz_api(model)
    npar  = n_params(L, nl)

    refs  = get_reference_states(L, n_up, n_dn, k_req, strategy="diverse",
                                 model=model, seed=seed)
    k     = len(refs)
    w     = np.array(scfg.weights_for_k(k), dtype=float)
    efns  = [make_energy_qnode(H_pl, r, L, nl) for r in refs]
    sfns  = [make_state_qnode(r, L, nl) for r in refs]
    rng   = np.random.default_rng(seed)

    if verbose:
        print(f"SSVQE  ({n_up}↑,{n_dn}↓)  k={k}  "
              f"{nl} layers  {npar} params  ansatz={'tj_ansatz' if model=='tj' else 'ansatz'}")
        print(f"  refs: {refs}")
        print(f"  weights: {w.tolist()}")

    best_cost = best_x = None
    history = []

    for r in range(scfg.RESTARTS):
        noise = scfg.WARM_NOISE[r] if r < len(scfg.WARM_NOISE) else scfg.WARM_NOISE[-1]
        x0 = rng.uniform(-0.5, 0.5, size=npar) * (1.0 + noise)

        def cost_fn(th):
            return sum(w[j] * efns[j](th) for j in range(k))

        gc = qml.grad(cost_fn)

        def fg(x):
            xp = qml.numpy.array(x, requires_grad=True)
            return float(cost_fn(xp)), np.array(gc(xp), dtype=float)

        t0  = time.perf_counter()
        res = minimize(fg, x0, method="L-BFGS-B", jac=True,
                       options={"maxiter": scfg.MAXITER,
                                "ftol":    scfg.FTOL,
                                "gtol":    scfg.GTOL})
        dt  = time.perf_counter() - t0
        th  = np.array(res.x)
        Es  = [float(ef(th)) for ef in efns]
        history.append({"restart": r+1, "cost": res.fun, "E": Es,
                        "iter": res.nit, "time": dt})

        if verbose:
            print(f"  r{r+1}/{scfg.RESTARTS}: cost={res.fun:+.8f}  "
                  f"iter={res.nit}  ({dt:.1f}s)")
            print(f"    E: {[f'{e:+.6f}' for e in Es]}")

        if best_cost is None or res.fun < best_cost:
            best_cost = res.fun
            best_x = th

    psis = [np.asarray(sf(best_x), complex).ravel() for sf in sfns]
    Es   = np.array([float(ef(best_x)) for ef in efns])

    sort_order = np.argsort(Es)
    Es = Es[sort_order]
    psis = [psis[int(idx)] for idx in sort_order]

    if verbose:
        print(f"    sorted E: {[f'{e:+.6f}' for e in Es]}")
        _check_orthogonality(psis, verbose)

    return Es, psis, {
        "history": history,
        "best_cost": best_cost,
        "sort_order": sort_order.tolist(),
    }


def _check_orthogonality(psis: list, verbose: bool = True) -> float:
    max_ov = 0.0
    k = len(psis)
    for i in range(k):
        for j in range(i+1, k):
            ov = abs(np.vdot(psis[i], psis[j]))**2
            max_ov = max(max_ov, ov)
            if verbose:
                mark = "✓" if ov < 1e-10 else "✗"
                print(f"    {mark} |⟨ψ{i}|ψ{j}⟩|² = {ov:.2e}")
    return max_ov
