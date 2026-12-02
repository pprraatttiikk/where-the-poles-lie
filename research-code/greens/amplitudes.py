

import numpy as np
from basis.fermion import build_all_annihilation


def compute_transition_amplitudes(psi0_N: np.ndarray,
                                  psis_Nm1: list,
                                  psis_Np1: list,
                                  L: int) -> tuple:

    nop    = 2 * L
    C_mats = build_all_annihilation(L)

    A_hole = np.zeros((len(psis_Nm1), nop), dtype=complex)
    A_part = np.zeros((len(psis_Np1), nop), dtype=complex)

    for i, Ci in enumerate(C_mats):
        Ci_psi0 = Ci @ psi0_N

        for m, psi_m in enumerate(psis_Nm1):
            A_hole[m, i] = np.vdot(psi_m, Ci_psi0)

        if len(psis_Np1) > 0:
            Cdi_psi0 = Ci.conj().T @ psi0_N
            for p, psi_p in enumerate(psis_Np1):
                A_part[p, i] = np.vdot(psi_p, Cdi_psi0)

    return A_hole, A_part


def print_amplitude_table(A_hole: np.ndarray, A_part: np.ndarray,
                           E_m1: np.ndarray, E_p1: np.ndarray, L: int,
                           E0: float = None):
    # helper: pole position label
    def pole(E):
        if E0 is not None:
            return E - E0
        return E

    elabel = "ω = E_m−E₀" if E0 is not None else "E_m (abs)"
    plabel = "ω = E_p−E₀" if E0 is not None else "E_p (abs)"

    # hole branch
    print(f"\n  Hole amplitudes  Σ_σ |⟨ψₘᴺ⁻¹|c_{{i,σ}}|ψ₀ᴺ⟩|²:")
    print(f"  {'state':>6}  {elabel:>12}  " +
          "  ".join([f"site {i}" for i in range(L)]) + "      Σ")
    for m in range(len(E_m1)):
        sw = [abs(A_hole[m, i])**2 + abs(A_hole[m, L+i])**2 for i in range(L)]
        print(f"  m={m:>3}   {pole(E_m1[m]):>+12.5f}  " +
              "  ".join([f"{v:>6.4f}" for v in sw]) +
              f"   {sum(sw):.4f}")
    total_hole = sum(
        abs(A_hole[m, i])**2 + abs(A_hole[m, L+i])**2
        for m in range(len(E_m1)) for i in range(L)
    )
    print(f"  {'':6}  {'':12}  " +
          "  ".join(["      " for _ in range(L)]) +
          f"   {total_hole:.4f}  ← total hole weight")

    # particle branch
    print(f"\n  Particle amplitudes  Σ_σ |⟨ψₚᴺ⁺¹|c†_{{i,σ}}|ψ₀ᴺ⟩|²:")
    if len(E_p1) == 0 or A_part.shape[0] == 0:
        print("  (no particle branch — t-J Mott gap at half-filling)")
        return
    print(f"  {'state':>6}  {plabel:>12}  " +
          "  ".join([f"site {i}" for i in range(L)]) + "      Σ")
    for p in range(len(E_p1)):
        sw = [abs(A_part[p, i])**2 + abs(A_part[p, L+i])**2 for i in range(L)]
        print(f"  p={p:>3}   {pole(E_p1[p]):>+12.5f}  " +
              "  ".join([f"{v:>6.4f}" for v in sw]) +
              f"   {sum(sw):.4f}")
    total_part = sum(
        abs(A_part[p, i])**2 + abs(A_part[p, L+i])**2
        for p in range(len(E_p1)) for i in range(L)
    )
    print(f"  {'':6}  {'':12}  " +
          "  ".join(["      " for _ in range(L)]) +
          f"   {total_part:.4f}  ← total particle weight")
    if E0 is not None:
        nop = A_hole.shape[1]
        print(f"\n  Spectral weight summary (K poles only):")
        print(f"    hole     = {total_hole:.4f}   (ideal with complete spectrum = 2L - N)")
        print(f"    particle = {total_part:.4f}   (ideal with complete spectrum = N)")
        print(f"    total    = {total_hole + total_part:.4f}   (ideal = 2L = {nop})")