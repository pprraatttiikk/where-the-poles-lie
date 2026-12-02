

import numpy as np


def sum_rule_check(omega: np.ndarray, A_k: np.ndarray,
                   label: str = "",
                   N_total: int = None, L: int = None) -> np.ndarray:

    integrals = np.array([np.trapezoid(A_k[ki], omega) for ki in range(len(A_k))])

    if N_total is not None and L is not None:
        ideal     = N_total / (2 * L)
        ideal_str = f"{ideal:.4f}  [= N/(2L) = {N_total}/{2*L}]"
        bar_scale = 10.0 / ideal
    else:
        ideal_str = "N/(2L)  (pass N_total, L for exact value)"
        bar_scale = 20.0

    print(f"\n=== Sum rule  int A(k,w) dw  {label} ===")
    for ki, val in enumerate(integrals):
        bar = "=" * int(max(0, val) * bar_scale)
        frac = f"  ({val/ideal*100:.0f}%)" if N_total and L else ""
        print(f"  k={ki}: {val:+.4f}{frac}  {bar}")
    print(f"  Mean:  {integrals.mean():.4f}  (ideal {ideal_str})")
    return integrals


def peak_comparison(omega: np.ndarray, A_k_vqe: np.ndarray,
                    A_k_ed: np.ndarray, L: int) -> dict:

    neg, pos = omega < 0, omega > 0
    results = {}

    print("\n=== Peak positions (ω at max A) ===")
    print(f"  {'k':>3}  {'VQE hole':>10}  {'ED hole':>10}  "
          f"{'Δhole':>8}  {'VQE part':>10}  {'ED part':>10}  {'Δpart':>8}")

    for ki in range(L):
        row = {}
        vh = eh = vp = ep = float('nan')

        if A_k_vqe[ki][neg].max() > 0.001:
            vh = omega[neg][np.argmax(A_k_vqe[ki][neg])]
        if A_k_ed is not None and A_k_ed[ki][neg].max() > 0.001:
            eh = omega[neg][np.argmax(A_k_ed[ki][neg])]
        if A_k_vqe[ki][pos].max() > 0.001:
            vp = omega[pos][np.argmax(A_k_vqe[ki][pos])]
        if A_k_ed is not None and A_k_ed[ki][pos].max() > 0.001:
            ep = omega[pos][np.argmax(A_k_ed[ki][pos])]

        dh = abs(vh - eh) if (not np.isnan(vh) and not np.isnan(eh)) else float('nan')
        dp = abs(vp - ep) if (not np.isnan(vp) and not np.isnan(ep)) else float('nan')

        print(f"  k={ki}  {vh:>+10.3f}  {eh:>+10.3f}  "
              f"{dh:>8.4f}  {vp:>+10.3f}  {ep:>+10.3f}  {dp:>8.4f}")

        row.update({"vh": vh, "eh": eh, "dh": dh, "vp": vp, "ep": ep, "dp": dp})
        results[ki] = row

    return results


def energy_convergence_summary(E_vqe: np.ndarray, E_ed: np.ndarray,
                                label: str, threshold: float = 0.05,
                                sort_by_energy: bool = True):
    E_vqe = np.asarray(E_vqe, dtype=float)
    E_ed = np.asarray(E_ed, dtype=float)

    if sort_by_energy:
        E_vqe = np.sort(E_vqe)
        E_ed = np.sort(E_ed)

    print(f"\n=== Energy convergence: {label} ===")
    if sort_by_energy:
        print("  comparing sorted spectra, not raw SSVQE state labels")

    for j, (ev, ee) in enumerate(zip(E_vqe, E_ed)):
        d = abs(ev - ee)
        if d < 0.002:
            mark = "✓✓"
        elif d < threshold:
            mark = "✓ "
        elif d < 0.2:
            mark = "~ "
        else:
            mark = "✗ "
        print(f"  {mark} j={j}: VQE={ev:+.8f}  ED={ee:+.8f}  Δ={d:.2e}")


def quasiparticle_residue(omega: np.ndarray, A_k: np.ndarray,
                           k_idx: int, peak_omega: float,
                           window: float = 0.3) -> float:

    mask = np.abs(omega - peak_omega) < window
    if mask.sum() < 2:
        return float('nan')
    return float(np.trapezoid(A_k[k_idx][mask], omega[mask]))