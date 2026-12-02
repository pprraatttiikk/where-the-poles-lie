

import numpy as np
import pennylane as qml
from basis.fermion import sector_pl_indices


# Pauli multiplication table

_TBL = {
    ('I','I'):(1,'I'),  ('I','X'):(1,'X'),   ('I','Y'):(1,'Y'),   ('I','Z'):(1,'Z'),
    ('X','I'):(1,'X'),  ('X','X'):(1,'I'),   ('X','Y'):(1j,'Z'),  ('X','Z'):(-1j,'Y'),
    ('Y','I'):(1,'Y'),  ('Y','X'):(-1j,'Z'), ('Y','Y'):(1,'I'),   ('Y','Z'):(1j,'X'),
    ('Z','I'):(1,'Z'),  ('Z','X'):(1j,'Y'),  ('Z','Y'):(-1j,'X'), ('Z','Z'):(1,'I'),
}

def _mul_strings(s1, s2):
    ph = 1+0j; res = []
    for p1, p2 in zip(s1, s2):
        p, r = _TBL[(p1, p2)]; ph *= p; res.append(r)
    return ph, ''.join(res)

def _jw(orb, dag, nq):
    pairs = [('X', 0.5), ('Y', -0.5j)] if dag else [('X', 0.5), ('Y', 0.5j)]
    out = []
    for ch, co in pairs:
        ops = ['I'] * nq
        ops[orb] = ch
        for k in range(orb):
            ops[k] = 'Z'
        out.append((co, ''.join(ops)))
    return out


def build_hubbard_pauli(L: int, t: float, U: float) -> qml.Hamiltonian:
    nq = 2 * L
    terms: dict = {}

    def add(c, p):
        terms[p] = terms.get(p, 0.0) + c

    bonds = [(i, (i + 1) % L) for i in range(L)]
    for i, j in bonds:
        for sp in [0, L]:
            oi, oj = i + sp, j + sp
            for ci, si in _jw(oi, True, nq):
                for cj, sj in _jw(oj, False, nq):
                    ph, ps = _mul_strings(si, sj)
                    add(-t * ci * cj * ph, ps)
            for ci, si in _jw(oj, True, nq):
                for cj, sj in _jw(oi, False, nq):
                    ph, ps = _mul_strings(si, sj)
                    add(-t * ci * cj * ph, ps)

    for i in range(L):
        pf = U / 4.0
        I = 'I' * nq
        add(pf, I)
        zu = list(I); zu[i]     = 'Z'; add(-pf, ''.join(zu))
        zd = list(I); zd[i+L]   = 'Z'; add(-pf, ''.join(zd))
        zz = list(I); zz[i] = 'Z'; zz[i+L] = 'Z'; add(pf, ''.join(zz))

    return _terms_to_hamiltonian(terms, nq)


def build_sector_matrix(L: int, t: float, U: float, n_up: int, n_dn: int,
                        model: str = "hubbard"):
    if model == "tj":
        from models.tj import build_tj_sector_matrix
        return build_tj_sector_matrix(L, t, None, n_up, n_dn)

    nq = 2 * L
    H_pl   = build_hubbard_pauli(L, t, U)
    H_full = qml.matrix(H_pl, wire_order=list(range(nq)))
    B_lsb, B_pl = sector_pl_indices(L, n_up, n_dn, model="hubbard")
    Hs = H_full[np.ix_(B_pl, B_pl)]
    Hs = (Hs + Hs.conj().T) / 2
    ev, vec = np.linalg.eigh(Hs)
    idx = np.argsort(np.real(ev))
    return H_pl, Hs, B_lsb, B_pl, np.real(ev[idx]), vec[:, idx]


# Internal helper

def _terms_to_hamiltonian(terms: dict, nq: int) -> qml.Hamiltonian:
    PM = {'X': qml.PauliX, 'Y': qml.PauliY, 'Z': qml.PauliZ}
    coeffs, ops = [], []
    for ps, c in terms.items():
        if abs(c) < 1e-12:
            continue
        coeffs.append(float(np.real(c)))
        active = [(q, p) for q, p in enumerate(ps) if p != 'I']
        if not active:
            ops.append(qml.Identity(0))
        else:
            q0, p0 = active[0]
            op = PM[p0](q0)
            for q, p in active[1:]:
                op = op @ PM[p](q)
            ops.append(op)
    return qml.Hamiltonian(coeffs, ops)
