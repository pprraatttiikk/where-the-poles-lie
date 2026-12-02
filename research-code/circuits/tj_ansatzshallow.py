

import numpy as np
import pennylane as qml
from itertools import combinations


# Parameter count

def n_params_tj(L: int, n_layers: int) -> int:
    return n_layers * 3 * L


# Reference state preparation

def prep_reference(ref: tuple, L: int):
    for i in ref[0]:
        qml.PauliX(wires=i)
    for i in ref[1]:
        qml.PauliX(wires=L + i)


# Gate primitives

def _fswap(q0: int, q1: int):
    qml.SWAP(wires=[q0, q1])
    qml.CZ(wires=[q0, q1])


def _iswap_like(theta: float, qi: int, qj: int):
    qml.IsingXX(theta, wires=[qi, qj])
    qml.IsingYY(theta, wires=[qi, qj])


def _iswap_like_pbc(theta: float, L: int, spin_offset: int):
    o = spin_offset

    for q in range(o + L - 1, o + 1, -1):
        _fswap(q - 1, q)

    _iswap_like(theta, o, o + 1)

    for q in range(o + 1, o + L - 1):
        _fswap(q, q + 1)


def _j_corr_gate(phi: float, i: int, j: int, L: int):
    ui, uj = i, j
    di, dj = i + L, j + L

    qml.IsingZZ(+0.50 * phi, wires=[ui, uj])
    qml.IsingZZ(+0.50 * phi, wires=[di, dj])

    qml.IsingZZ(+0.50 * phi, wires=[ui, di])
    qml.IsingZZ(+0.50 * phi, wires=[uj, dj])

    qml.IsingZZ(-0.50 * phi, wires=[ui, dj])
    qml.IsingZZ(-0.50 * phi, wires=[uj, di])


# Main ansatz layer

def tj_ansatz_layer(params: np.ndarray, L: int, n_layers: int) -> int:
    k = 0
    for _ in range(n_layers):

        # Block 1: up-register hopping-like entanglers
        for bond in range(L - 1):
            i, j = bond, bond + 1
            _iswap_like(params[k + bond], i, j)

        _iswap_like_pbc(params[k + L - 1], L, spin_offset=0)
        k += L

        # Block 2: down-register hopping-like entanglers
        for bond in range(L - 1):
            i, j = bond, bond + 1
            _iswap_like(params[k + bond], i + L, j + L)

        _iswap_like_pbc(params[k + L - 1], L, spin_offset=L)
        k += L

        # Block 3: J-inspired correlation block
        for bond in range(L - 1):
            i, j = bond, bond + 1
            _j_corr_gate(params[k + bond], i, j, L)

        _j_corr_gate(params[k + L - 1], L - 1, 0, L)
        k += L

    return k


# QNode factories

def make_energy_qnode_tj(H_pl, ref: tuple, L: int, n_layers: int,
                         diff_method: str = "backprop") -> callable:
    nq = 2 * L
    dev = qml.device("default.qubit", wires=nq, shots=None)

    @qml.qnode(dev, diff_method=diff_method)
    def energy_fn(params):
        prep_reference(ref, L)
        tj_ansatz_layer(params, L, n_layers)
        return qml.expval(H_pl)

    return energy_fn


def make_state_qnode_tj(ref: tuple, L: int, n_layers: int) -> callable:
    nq = 2 * L
    dev = qml.device("default.qubit", wires=nq, shots=None)

    @qml.qnode(dev)
    def state_fn(params):
        prep_reference(ref, L)
        tj_ansatz_layer(params, L, n_layers)
        return qml.state()

    return state_fn


# Reference state selection

def get_reference_states_tj(L: int, n_up: int, n_dn: int, k: int,
                            seed: int = 0) -> list:
    all_refs = [
        (u, d)
        for u in combinations(range(L), n_up)
        for d in combinations(range(L), n_dn)
        if not set(u) & set(d)
    ]
    if len(all_refs) <= k:
        return all_refs[:k]
    return _diverse_refs(all_refs, L, k, seed)


def _ref_to_int(ref, L):
    s = 0
    for i in ref[0]:
        s |= (1 << i)
    for i in ref[1]:
        s |= (1 << (L + i))
    return s


def _diverse_refs(all_refs, L, k, seed):
    rng = np.random.default_rng(seed)
    first = all_refs[int(rng.integers(0, len(all_refs)))]
    chosen = [first]
    ints = [_ref_to_int(first, L)]

    while len(chosen) < k:
        best = best_score = None
        for r in all_refs:
            ri = _ref_to_int(r, L)
            if ri in ints:
                continue
            score = min(bin(ri ^ ci).count("1") for ci in ints)
            if best_score is None or score > best_score:
                best_score, best = score, r
        if best is None:
            break
        chosen.append(best)
        ints.append(_ref_to_int(best, L))
    return chosen


# Quick sanity test

if __name__ == "__main__":
    print("=== tj_ansatz.py (shallow surrogate) sanity check ===")
    print()

    L = 2
    nl = 1
    nq = 2 * L
    np_ = n_params_tj(L, nl)
    print(f"L={L}, n_layers={nl}, n_params={np_}")
    print()

    rng = np.random.default_rng(42)
    params = rng.uniform(-0.5, 0.5, size=np_)

    ref = ((0,), (1,))

    dev = qml.device("default.qubit", wires=nq, shots=None)

    @qml.qnode(dev)
    def state_fn(params):
        prep_reference(ref, L)
        tj_ansatz_layer(params, L, nl)
        return qml.state()

    psi = np.array(state_fn(params))

    def is_physical(idx, L=2, nq=4):
        bits = format(idx, f"0{nq}b")
        for s in range(L):
            u = int(bits[s])
            d = int(bits[s + L])
            if u == 1 and d == 1:
                return False
        return True

    doublon_wt = sum(abs(psi[i])**2 for i in range(2**nq) if not is_physical(i, L, nq))
    total_wt = sum(abs(psi[i])**2 for i in range(2**nq))

    print(f"State norm:     {total_wt:.6f}  (should be 1.0)")
    print(f"Doublon weight: {doublon_wt:.2e}  (not necessarily zero in shallow version)")
    print()

    def decode(idx, L=2, nq=4):
        bits = format(idx, f"0{nq}b")
        sites = []
        for s in range(L):
            u, d = int(bits[s]), int(bits[s + L])
            sites.append(
                "∅" if (u == 0 and d == 0) else
                "↑" if (u == 1 and d == 0) else
                "↓" if (u == 0 and d == 1) else "X"
            )
        return "|" + ",".join(sites) + "⟩"

    print("Non-zero amplitudes:")
    for i in range(2**nq):
        if abs(psi[i]) > 1e-6:
            mark = "✓" if is_physical(i, L, nq) else "✗ DOUBLON"
            print(f"  {decode(i)}: {psi[i]:.4f}  {mark}")

    print()
    refs = get_reference_states_tj(L, n_up=1, n_dn=1, k=2)
    print(f"Reference states (k=2): {refs}")


def n_params(L: int, n_layers: int) -> int:
    return n_params_tj(L, n_layers)

def make_energy_qnode(H_pl, ref: tuple, L: int, n_layers: int,
                      diff_method: str = "backprop"):
    return make_energy_qnode_tj(H_pl, ref, L, n_layers, diff_method=diff_method)

def make_state_qnode(ref: tuple, L: int, n_layers: int):
    return make_state_qnode_tj(ref, L, n_layers)

def get_reference_states(L: int, n_up: int, n_dn: int, k: int,
                         strategy: str = "diverse", model: str = "tj", seed: int = 0):
    return get_reference_states_tj(L, n_up, n_dn, k, seed=seed)