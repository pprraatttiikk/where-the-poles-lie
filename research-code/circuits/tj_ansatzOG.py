

import numpy as np
from scipy.linalg import expm as _matrix_exp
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

def _cc_iswap(theta: float, qi: int, qj: int, ctrl_a: int, ctrl_b: int):
    qml.PauliX(wires=ctrl_a)
    qml.PauliX(wires=ctrl_b)

    def iswap_gate():
        qml.IsingXX(theta, wires=[qi, qj])
        qml.IsingYY(theta, wires=[qi, qj])

    qml.ctrl(iswap_gate, control=[ctrl_a, ctrl_b])()

    qml.PauliX(wires=ctrl_b)
    qml.PauliX(wires=ctrl_a)


def _jw_pbc_string(L: int, spin_offset: int):
    o = spin_offset
    for q in range(o + 1, o + L - 1):
        qml.PauliZ(wires=q)


def _j_diag_gate(phi: float, i: int, j: int, L: int):
    qi, qj = i, j
    qdi, qdj = i + L, j + L
    c = 1.0 / 16.0

    qml.IsingZZ( 2 * phi * c, wires=[qi,  qj ])
    qml.IsingZZ( 2 * phi * c, wires=[qdi, qdj])

    qml.IsingZZ( 2 * phi * c, wires=[qi,  qdi])
    qml.IsingZZ( 2 * phi * c, wires=[qj,  qdj])

    qml.IsingZZ(-2 * phi * c, wires=[qi,  qdj])
    qml.IsingZZ(-2 * phi * c, wires=[qj,  qdi])

    qml.CNOT(wires=[qi,  qj ])
    qml.CNOT(wires=[qj,  qdi])
    qml.CNOT(wires=[qdi, qdj])
    qml.RZ(2 * phi * c, wires=qdj)
    qml.CNOT(wires=[qdi, qdj])
    qml.CNOT(wires=[qj,  qdi])
    qml.CNOT(wires=[qi,  qj ])


def _j_offdiag_gate(phi: float, i: int, j: int, L: int):
    qi, qj = i, j
    qdi, qdj = i + L, j + L
    wires = [qi, qj, qdi, qdj]
    nq_local = 4
    dim = 2**nq_local

    idx_A = 0b1001
    idx_B = 0b0110

    c = qml.math.cos(phi / 2)
    s = qml.math.sin(phi / 2)

    rows = []
    for r in range(dim):
        row = []
        for col in range(dim):
            if r == idx_A and col == idx_A:
                val = c
            elif r == idx_B and col == idx_A:
                val = 1j * s
            elif r == idx_A and col == idx_B:
                val = 1j * s
            elif r == idx_B and col == idx_B:
                val = c
            else:
                val = 1.0 if r == col else 0.0
            row.append(val)
        rows.append(qml.math.stack(row))
    U_local = qml.math.stack(rows)

    qml.QubitUnitary(U_local, wires=wires)


# PBC hopping with JW string

def _cc_iswap_pbc(theta: float, L: int, spin_offset: int, dn_offset: int):
    o  = spin_offset
    od = dn_offset
    ctrl_a = od + L - 1
    ctrl_b = od

    for q in range(o + L - 1, o + 1, -1):
        _fswap(q - 1, q)

    _cc_iswap(theta, qi=o, qj=o + 1, ctrl_a=ctrl_a, ctrl_b=ctrl_b)

    for q in range(o + 1, o + L - 1):
        _fswap(q, q + 1)


def _fswap(q0: int, q1: int):
    qml.SWAP(wires=[q0, q1])
    qml.CZ(wires=[q0, q1])


# Main ansatz layer

def tj_ansatz_layer(params: np.ndarray, L: int, n_layers: int) -> int:
    k = 0
    for _ in range(n_layers):

        # Block 1: spin-up CC-iSWAP hopping
        for bond in range(L - 1):
            i, j    = bond, bond + 1
            ctrl_a  = i + L
            ctrl_b  = j + L
            _cc_iswap(params[k + bond], qi=i, qj=j,
                      ctrl_a=ctrl_a, ctrl_b=ctrl_b)

        _cc_iswap_pbc(params[k + L - 1], L,
                      spin_offset=0, dn_offset=L)
        k += L

        # Block 2: spin-dn CC-iSWAP hopping
        for bond in range(L - 1):
            i, j    = bond, bond + 1
            qi, qj  = i + L, j + L
            ctrl_a  = i
            ctrl_b  = j
            _cc_iswap(params[k + bond], qi=qi, qj=qj,
                      ctrl_a=ctrl_a, ctrl_b=ctrl_b)

        _cc_iswap_pbc(params[k + L - 1], L,
                      spin_offset=L, dn_offset=0)
        k += L

        # Blocks 3+4: J exchange per bond
        for bond in range(L - 1):
            i, j = bond, bond + 1
            _j_diag_gate(params[k + bond], i, j, L)
            _j_offdiag_gate(params[k + bond], i, j, L)

        _j_diag_gate(params[k + L - 1], L - 1, 0, L)
        _j_offdiag_gate(params[k + L - 1], L - 1, 0, L)
        k += L

    return k


# QNode factories

def make_energy_qnode_tj(H_pl, ref: tuple, L: int, n_layers: int,
                         diff_method: str = "backprop") -> callable:
    nq  = 2 * L
    dev = qml.device("default.qubit", wires=nq, shots=None)

    @qml.qnode(dev, diff_method=diff_method)
    def energy_fn(params):
        prep_reference(ref, L)
        tj_ansatz_layer(params, L, n_layers)
        return qml.expval(H_pl)

    return energy_fn


def make_state_qnode_tj(ref: tuple, L: int, n_layers: int) -> callable:
    nq  = 2 * L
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
    for i in ref[0]: s |= (1 << i)
    for i in ref[1]: s |= (1 << (L + i))
    return s


def _diverse_refs(all_refs, L, k, seed):
    rng  = np.random.default_rng(seed)
    first = all_refs[int(rng.integers(0, len(all_refs)))]
    chosen = [first]
    ints   = [_ref_to_int(first, L)]

    while len(chosen) < k:
        best = best_score = None
        for r in all_refs:
            ri = _ref_to_int(r, L)
            if ri in ints:
                continue
            score = min(bin(ri ^ ci).count('1') for ci in ints)
            if best_score is None or score > best_score:
                best_score, best = score, r
        if best is None:
            break
        chosen.append(best)
        ints.append(_ref_to_int(best, L))
    return chosen


# Quick sanity test

if __name__ == "__main__":
    import pennylane as qml

    print("=== tj_ansatz.py sanity check ===")
    print()

    L  = 2
    nl = 1
    nq = 2 * L
    np_ = n_params_tj(L, nl)
    print(f"L={L}, n_layers={nl}, n_params={np_}")
    print()

    rng    = np.random.default_rng(42)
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
        for s in range(L):
            if ((idx>>(nq-1-s))&1)==1 and ((idx>>(nq-1-(s+L)))&1)==1:
                return False
        return True

    doublon_wt = sum(abs(psi[i])**2 for i in range(2**nq)
                     if not is_physical(i, L, nq))
    total_wt   = sum(abs(psi[i])**2 for i in range(2**nq))

    print(f"State norm:     {total_wt:.6f}  (should be 1.0)")
    print(f"Doublon weight: {doublon_wt:.2e} (should be ~0)")
    print()

    def decode(idx, L=2, nq=4):
        bits = format(idx, f'0{nq}b')
        sites = []
        for s in range(L):
            u, d = int(bits[s]), int(bits[s+L])
            sites.append('∅' if(u==0 and d==0) else
                         '↑' if(u==1 and d==0) else
                         '↓' if(u==0 and d==1) else 'X')
        return '|' + ','.join(sites) + '⟩'

    print("Non-zero amplitudes:")
    for i in range(2**nq):
        if abs(psi[i]) > 1e-6:
            mark = "✓" if is_physical(i, L, nq) else "✗ DOUBLON"
            print(f"  {decode(i)}: {psi[i]:.4f}  {mark}")

    print()
    refs = get_reference_states_tj(L, n_up=1, n_dn=1, k=2)
    print(f"Reference states (k=2): {refs}")
    print()
    print("n_params comparison:")
    print(f"  HVA (ansatz.py):    {3*L*nl} params/layer")
    print(f"  tj_ansatz.py:       {np_} params/layer  (same count)")

def n_params(L: int, n_layers: int) -> int:
    return n_params_tj(L, n_layers)

def make_energy_qnode(H_pl, ref: tuple, L: int, n_layers: int, diff_method: str = "backprop"):
    return make_energy_qnode_tj(H_pl, ref, L, n_layers, diff_method=diff_method)

def make_state_qnode(ref: tuple, L: int, n_layers: int):
    return make_state_qnode_tj(ref, L, n_layers)

def get_reference_states(L: int, n_up: int, n_dn: int, k: int, strategy: str = "diverse", model: str = "tj", seed: int = 0):
    return get_reference_states_tj(L, n_up, n_dn, k, seed=seed)
