
import numpy as np
from itertools import combinations
import pennylane as qml


def n_params(L: int, n_layers: int) -> int:
    return n_layers * (5 * L)


def prep_reference(ref: tuple, L: int):

    for i in ref[0]:
        qml.PauliX(wires=i)

    for i in ref[1]:
        qml.PauliX(wires=L + i)


def _nearest_neighbor_hopping(theta, i: int, j: int):
    qml.IsingXX(theta, wires=[i, j])
    qml.IsingYY(theta, wires=[i, j])


def _pbc_jw_hopping(theta, wires):
    L = len(wires)

    if L < 3:
        return

    x_word = "X" + "Z" * (L - 2) + "X"
    y_word = "Y" + "Z" * (L - 2) + "Y"

    qml.PauliRot(theta, x_word, wires=wires)
    qml.PauliRot(theta, y_word, wires=wires)


def ansatz_layer(params: np.ndarray, L: int, n_layers: int) -> int:

    k = 0

    expected = n_params(L, n_layers)
    if len(params) < expected:
        raise ValueError(
            f"Not enough parameters for Hubbard ansatz: got {len(params)}, "
            f"expected at least {expected}."
        )

    for _ in range(n_layers):
        for i in range(L - 1):
            _nearest_neighbor_hopping(params[k], i, i + 1)
            k += 1

        _pbc_jw_hopping(params[k], wires=list(range(L)))
        k += 1

        for i in range(L - 1):
            _nearest_neighbor_hopping(params[k], L + i, L + i + 1)
            k += 1

        _pbc_jw_hopping(params[k], wires=list(range(L, 2 * L)))
        k += 1

        for i in range(L):
            qml.IsingZZ(params[k], wires=[i, L + i])
            k += 1

        for q in range(2 * L):
            qml.RZ(params[k], wires=q)
            k += 1

    return k


def get_reference_states(L: int, n_up: int, n_dn: int,
                         k: int, strategy: str = "diverse",
                         model: str = "hubbard",
                         seed: int = 0) -> list:
    if model == "tj":
        from basis.fermion import tj_sector_states_lsb
        valid_states = list(tj_sector_states_lsb(L, n_up, n_dn))
        all_refs = _states_to_refs(valid_states, L, n_up, n_dn)
    else:
        all_refs = [
            (u, d)
            for u in combinations(range(L), n_up)
            for d in combinations(range(L), n_dn)
        ]

    if strategy == "cartesian" or len(all_refs) <= k:
        return all_refs[:k]

    return _diverse_refs(all_refs, L, k, seed)


def _states_to_refs(states, L, n_up, n_dn):
    refs = []

    for s in states:
        s = int(s)

        up = tuple(i for i in range(L) if (s >> i) & 1)
        dn = tuple(i for i in range(L) if (s >> (i + L)) & 1)

        if len(up) == n_up and len(dn) == n_dn:
            refs.append((up, dn))

    return refs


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
        best = None
        best_score = None

        for r in all_refs:
            ri = _ref_to_int(r, L)

            if ri in ints:
                continue

            score = min(bin(ri ^ ci).count("1") for ci in ints)

            if best_score is None or score > best_score:
                best_score = score
                best = r

        if best is None:
            break

        chosen.append(best)
        ints.append(_ref_to_int(best, L))

    return chosen


def make_energy_qnode(H_pl, ref: tuple, L: int, n_layers: int,
                      diff_method: str = "backprop") -> callable:
    nq = 2 * L
    dev = qml.device("default.qubit", wires=nq, shots=None)

    @qml.qnode(dev, diff_method=diff_method)
    def energy_fn(params):
        prep_reference(ref, L)
        ansatz_layer(params, L, n_layers)
        return qml.expval(H_pl)

    return energy_fn


def make_state_qnode(ref: tuple, L: int, n_layers: int) -> callable:
    nq = 2 * L
    dev = qml.device("default.qubit", wires=nq, shots=None)

    @qml.qnode(dev)
    def state_fn(params):
        prep_reference(ref, L)
        ansatz_layer(params, L, n_layers)
        return qml.state()

    return state_fn
