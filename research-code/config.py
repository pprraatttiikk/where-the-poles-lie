

from dataclasses import dataclass, field
from typing import Tuple, List
import numpy as np


# Model choices

SUPPORTED_MODELS = ("hubbard", "tj")

@dataclass
class ModelConfig:
    model:    str   = "hubbard"
    L:        int   = 4
    t:        float = 1.0
    U:        float = 2.0
    J:        float = None
    N_UP:     int   = 2
    N_DN:     int   = 2

    def __post_init__(self):
        assert self.model in SUPPORTED_MODELS, f"model must be one of {SUPPORTED_MODELS}"
        assert self.L >= 2, "Need at least L=2 sites"
        assert self.N_UP >= 0 and self.N_DN >= 0
        if self.model == "tj":
            if self.J is None:
                assert self.U and self.U > 0, "t-J: set J explicitly, or set U>0 to use J=4t²/U"
                self.J = 4 * self.t**2 / self.U
            assert self.N_UP + self.N_DN <= self.L, \
                f"t-J: N_UP+N_DN={self.N_UP+self.N_DN} > L={self.L} (no double occupancy)"

    @property
    def nq(self): return 2 * self.L

    @property
    def label(self):
        if self.model == "hubbard":
            return f"Hubbard_L{self.L}_U{self.U}_t{self.t}_pbc"
        else:
            return f"tJ_L{self.L}_J{self.J:.3f}_t{self.t}_pbc"



    @property
    def spin_symmetric(self) -> bool:
        return self.N_UP == self.N_DN

    @property
    def is_spin_mirror_of(self) -> tuple:
        return (self.N_DN, self.N_UP)

    @property
    def np1_forbidden(self) -> bool:
        return self.model == "tj" and (self.N_UP + self.N_DN) >= self.L

    def _sector_reuse(self, a: tuple, b: tuple) -> bool:
        return a == b or a == (b[1], b[0])

    def nm1_sectors(self):
        candidates = []
        if self.N_UP - 1 >= 0:
            candidates.append((self.N_UP - 1, self.N_DN))
        if self.N_DN - 1 >= 0:
            candidates.append((self.N_UP, self.N_DN - 1))

        if len(candidates) == 2 and self._sector_reuse(*candidates):
            return [candidates[0]]
        return candidates

    def np1_sectors(self):
        if self.np1_forbidden:
            return []

        candidates = [(self.N_UP + 1, self.N_DN),
                      (self.N_UP,     self.N_DN + 1)]

        if self.model == "tj":
            candidates = [s for s in candidates if s[0] + s[1] <= self.L]

        if len(candidates) == 2 and self._sector_reuse(*candidates):
            return [candidates[0]]
        return candidates

    def sector_K(self, nu: int, nd: int, K_max: int) -> int:
        if nu == 0 or nd == 0:
            return 1
        imbalance = abs(nu - nd)
        if imbalance >= self.L // 2:
            return max(2, K_max // 2)
        return K_max

    def symmetry_summary(self) -> str:
        nm1 = self.nm1_sectors()
        np1 = self.np1_sectors()
        lines = []
        if self.spin_symmetric:
            lines.append(f"  ✓ Equal filling ({self.N_UP}↑={self.N_DN}↓): "
                         f"N±1 sector pairs are spin-mirrors → compute 1, reuse 1 (saves ~50%)")
        else:
            mirror = self.is_spin_mirror_of
            if mirror != (self.N_UP, self.N_DN):
                lines.append(f"  ↔ Spin mirror of this config: "
                             f"({mirror[0]}↑,{mirror[1]}↓) has identical physics")
            if len(nm1) == 1:
                lines.append(f"  ✓ N-1 sectors are spin-mirrors → compute 1, reuse 1")
            else:
                lines.append(f"  N-1 sectors are distinct: {nm1}")
            if not np1:
                lines.append(f"  ✗ N+1 forbidden (t-J Mott gap)")
            elif len(np1) == 1:
                lines.append(f"  ✓ N+1 sectors are spin-mirrors → compute 1, reuse 1")
            else:
                lines.append(f"  N+1 sectors are distinct: {np1}")
        return "\n".join(lines)


# Circuit / ansatz

@dataclass
class CircuitConfig:
    N_LAYERS_VQE:   int = 6
    N_LAYERS_SSVQE: int = 6

    def n_params(self, L, which="vqe", model="hubbard"):
        nl = self.N_LAYERS_VQE if which == "vqe" else self.N_LAYERS_SSVQE
        if model == "tj":
            return nl * 3 * L
        return nl * (5 * L)

    def scaling_note(self, L, model="hubbard"):
        tag = "tj_ansatz" if model == "tj" else "ansatz"
        return (f"  Ansatz: {tag}\n"
                f"  VQE:   {self.N_LAYERS_VQE} layers × {L} sites = "
                f"{self.n_params(L, 'vqe', model=model)} params\n"
                f"  SSVQE: {self.N_LAYERS_SSVQE} layers × {L} sites = "
                f"{self.n_params(L, 'ssvqe', model=model)} params")


# VQE solver

@dataclass
class VQEConfig:
    MAXITER:   int   = 600
    RESTARTS:  int   = 3
    FTOL:      float = 1e-12
    GTOL:      float = 1e-9
    INIT_SCALE: float = 0.3


# SSVQE solver

@dataclass
class SSVQEConfig:
    K_PM:       int         = 3
    MAXITER:    int         = 1200
    RESTARTS:   int         = 3
    WEIGHTS:    List[float] = field(default_factory=lambda: [
        2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.85, 0.70
    ])
    FTOL:       float       = 1e-12
    GTOL:       float       = 1e-7
    WARM_NOISE: List[float] = field(default_factory=lambda: [0.02, 0.15, 0.4, 0.7])

    def weights_for_k(self, k):
        base = list(self.WEIGHTS[:k])
        if len(base) < k:
            if len(base) >= 2:
                step = base[-2] - base[-1]
            else:
                step = 0.15
            while len(base) < k:
                nxt = base[-1] - step
                nxt = max(nxt, base[-1] * 0.85, 0.1)
                base.append(round(nxt, 4))
        return list(base[:k])


# Green's function

@dataclass
class GFConfig:
    OMEGA_MIN: float = -6.0
    OMEGA_MAX: float = +6.0
    OMEGA_PTS: int   = 2000
    ETA:       float = 0.05


# Top-level config bundle

@dataclass
class Config:
    model:   ModelConfig   = field(default_factory=ModelConfig)
    circuit: CircuitConfig = field(default_factory=CircuitConfig)
    vqe:     VQEConfig     = field(default_factory=VQEConfig)
    ssvqe:   SSVQEConfig   = field(default_factory=SSVQEConfig)
    gf:      GFConfig      = field(default_factory=GFConfig)
    seed:    int           = 42
    out_dir: str           = "results"

    def summary(self):
        m = self.model
        print("=" * 60)
        print(f"Config: {m.model.upper()}  L={m.L}  t={m.t}  "
              f"{'U='+str(m.U) if m.model=='hubbard' else 'J='+f'{m.J:.3f}'}")
        print(f"  Sector: ({m.N_UP}↑, {m.N_DN}↓)  BC: periodic (PBC)")
        print(f"  Qubits: {m.nq}  Full Hilbert dim: {4**m.L}")
        print(f"  GF:  ω ∈ [{self.gf.OMEGA_MIN}, {self.gf.OMEGA_MAX}]  "
              f"η={self.gf.ETA}  K_PM={self.ssvqe.K_PM}")
        print(self.circuit.scaling_note(m.L, model=m.model))
        print("Symmetry:")
        print(m.symmetry_summary())
        print("=" * 60)


# Preset configs for common use cases

def preset_hubbard_small() -> Config:
    return Config(
        model=ModelConfig(model="hubbard", L=4, U=2.0, N_UP=2, N_DN=2),
        circuit=CircuitConfig(N_LAYERS_VQE=6, N_LAYERS_SSVQE=6),
        vqe=VQEConfig(MAXITER=400, RESTARTS=2),
        ssvqe=SSVQEConfig(K_PM=3, MAXITER=800, RESTARTS=2),
    )

def preset_hubbard_accurate() -> Config:
    return Config(
        model=ModelConfig(model="hubbard", L=4, U=2.0, N_UP=2, N_DN=2),
        circuit=CircuitConfig(N_LAYERS_VQE=8, N_LAYERS_SSVQE=8),
        vqe=VQEConfig(MAXITER=800, RESTARTS=4),
        ssvqe=SSVQEConfig(K_PM=5, MAXITER=1500, RESTARTS=4,
                          WEIGHTS=[2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.85, 0.70]),
    )

def preset_tj_half_filling() -> Config:
    return Config(
        model=ModelConfig(model="tj", L=4, t=1.0, U=10.0, N_UP=2, N_DN=2),
        circuit=CircuitConfig(N_LAYERS_VQE=6, N_LAYERS_SSVQE=6),
        ssvqe=SSVQEConfig(K_PM=3),
    )

def preset_tj_doped() -> Config:
    return Config(
        model=ModelConfig(model="tj", L=4, t=1.0, J=0.3, N_UP=2, N_DN=1),
        circuit=CircuitConfig(N_LAYERS_VQE=6, N_LAYERS_SSVQE=6),
        ssvqe=SSVQEConfig(K_PM=3),
    )

def preset_larger_system() -> Config:
    return Config(
        model=ModelConfig(model="hubbard", L=6, U=2.0, N_UP=3, N_DN=3),
        circuit=CircuitConfig(N_LAYERS_VQE=10, N_LAYERS_SSVQE=10),
        vqe=VQEConfig(MAXITER=1000, RESTARTS=5),
        ssvqe=SSVQEConfig(K_PM=4, MAXITER=2000, RESTARTS=5),
    )