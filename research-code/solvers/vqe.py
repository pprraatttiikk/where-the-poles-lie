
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



def run_vqe(H_pl, cfg: Config, n_up: int, n_dn: int,
            seed: int = None, verbose: bool = True) -> tuple:
    seed  = seed if seed is not None else cfg.seed
    L     = cfg.model.L
    nl    = cfg.circuit.N_LAYERS_VQE
    vcfg  = cfg.vqe
    model = cfg.model.model
    n_params, make_energy_qnode, make_state_qnode, get_reference_states = _ansatz_api(model)
    npar  = n_params(L, nl)

    ref   = get_reference_states(L, n_up, n_dn, 1, model=model, seed=seed)[0]
    ef    = make_energy_qnode(H_pl, ref, L, nl)
    sf    = make_state_qnode(ref, L, nl)
    rng   = np.random.default_rng(seed)

    if verbose:
        print(f"VQE  ({n_up}↑,{n_dn}↓)  {nl} layers  {npar} params  ansatz={'tj_ansatz' if model=='tj' else 'ansatz'}")

    best_E = best_x = None
    history = []

    for r in range(vcfg.RESTARTS):
        x0 = rng.uniform(-vcfg.INIT_SCALE, vcfg.INIT_SCALE, size=npar)

        def fg(x):
            xp = qml.numpy.array(x, requires_grad=True)
            E  = float(ef(xp))
            g  = np.array(qml.grad(ef)(xp), dtype=float)
            return E, g

        t0  = time.perf_counter()
        res = minimize(fg, x0, method="L-BFGS-B", jac=True,
                       options={"maxiter": vcfg.MAXITER,
                                "ftol":    vcfg.FTOL,
                                "gtol":    vcfg.GTOL})
        dt  = time.perf_counter() - t0
        history.append({"restart": r+1, "E": res.fun, "iter": res.nit, "time": dt})

        if verbose:
            print(f"  r{r+1}/{vcfg.RESTARTS}: E={res.fun:+.10f}  "
                  f"iter={res.nit}  ({dt:.1f}s)")

        if best_E is None or res.fun < best_E:
            best_E = res.fun
            best_x = np.array(res.x)

    psi = np.asarray(sf(best_x), complex).ravel()

    return float(best_E), psi, {"history": history, "best_energy": best_E}
