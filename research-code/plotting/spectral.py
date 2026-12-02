import numpy as np
import matplotlib.pyplot as plt
import os

from plotting.mplsetup import (apply_thesis_style, model_title_str,
                                LBL_OMEGA, LBL_AKW, LBL_AII, LBL_AIJW,
                                LBL_SW, LBL_POLE, LBL_OMEGA_SHORT)


def _csv_path_from_fig_path(save_path: str, suffix: str = "") -> str:
    root, _ = os.path.splitext(save_path)
    return f"{root}{suffix}.csv"


def _save_csv(path: str, header: list[str], data: np.ndarray):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savetxt(path, data, delimiter=",", header=",".join(header), comments="")
    print(f"  Saved data: {path}")


def _weights(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A)
    if A.size == 0:
        return np.array([])
    return np.sum(np.abs(A) ** 2, axis=1)


def transition_poles_and_weights(E0, E_hole, E_part, A_hole, A_part):
    E_hole = np.asarray(E_hole)
    E_part = np.asarray(E_part)

    hole_poles = E0 - E_hole
    part_poles = E_part - E0 if len(E_part) > 0 else np.array([])

    hole_w = _weights(A_hole)
    part_w = _weights(A_part)

    poles = np.concatenate([hole_poles, part_poles])
    weights = np.concatenate([hole_w, part_w])
    branch = np.array(["hole"] * len(hole_poles) + ["particle"] * len(part_poles))

    return poles, weights, branch


def _cluster_centers(values: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    values = np.sort(np.asarray(values, dtype=float))
    if values.size == 0:
        return np.array([])

    clusters = [[values[0]]]
    for x in values[1:]:
        if abs(x - np.mean(clusters[-1])) <= tol:
            clusters[-1].append(x)
        else:
            clusters.append([x])

    return np.array([np.mean(c) for c in clusters])


def _sum_weights_on_centers(poles: np.ndarray, weights: np.ndarray, centers: np.ndarray,
                            tol: float = 1e-6) -> np.ndarray:
    poles = np.asarray(poles, dtype=float)
    weights = np.asarray(weights, dtype=float)
    out = np.zeros(len(centers), dtype=float)

    for i, c in enumerate(centers):
        mask = np.abs(poles - c) <= tol
        out[i] = np.sum(weights[mask])

    return out


def binned_transition_weights(E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed,
                              E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe,
                              pole_tol: float = 1e-6):
    poles_ed, weights_ed, _ = transition_poles_and_weights(
        E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed
    )
    poles_vqe, weights_vqe, _ = transition_poles_and_weights(
        E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe
    )

    centers = _cluster_centers(np.concatenate([poles_ed, poles_vqe]), tol=pole_tol)
    ed_binned = _sum_weights_on_centers(poles_ed, weights_ed, centers, tol=pole_tol)
    vqe_binned = _sum_weights_on_centers(poles_vqe, weights_vqe, centers, tol=pole_tol)

    return centers, ed_binned, vqe_binned


def save_spectral_data(omega, A_k_vqe, A_k_ed, csv_path: str):
    header = ["omega"]
    cols = [omega]

    L = A_k_vqe.shape[0]
    for ki in range(L):
        if A_k_ed is not None:
            header.append(f"A_k{ki}_ED")
            cols.append(A_k_ed[ki])
        header.append(f"A_k{ki}_VQE_SSVQE")
        cols.append(A_k_vqe[ki])

    _save_csv(csv_path, header, np.column_stack(cols))


def save_site_gf_data(omega, G_site, csv_path: str):
    n_ops = G_site.shape[0]
    header = ["omega"]
    cols = [omega]

    for i in range(n_ops):
        for j in range(n_ops):
            header.append(f"A_{i}_{j}")
            cols.append(-np.imag(G_site[i, j, :]) / np.pi)

    _save_csv(csv_path, header, np.column_stack(cols))


def save_transition_data(E0, E_hole, E_part, A_hole, A_part,
                         E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed,
                         csv_path: str):
    rows = []

    def add_rows(method, branch, E0_ref, energies, amps):
        energies = np.asarray(energies)
        weights = _weights(amps)
        for idx, (E, W) in enumerate(zip(energies, weights)):
            pole = E0_ref - E if branch == "hole" else E - E0_ref
            rows.append([method, branch, idx, E, pole, W])

    if A_hole_ed is not None:
        add_rows("ED", "hole", E0_ed, E_hole_ed, A_hole_ed)
        add_rows("ED", "particle", E0_ed, E_part_ed, A_part_ed)

    add_rows("VQE_SSVQE", "hole", E0, E_hole, A_hole)
    add_rows("VQE_SSVQE", "particle", E0, E_part, A_part)

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w") as f:
        f.write("method,branch,state_index,energy,pole_position,total_weight\n")
        for row in rows:
            f.write(",".join(map(str, row)) + "\n")
    print(f"  Saved data: {csv_path}")


def save_total_transition_data(E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed,
                               E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe,
                               csv_path: str, pole_tol: float = 1e-6):
    centers, ed_binned, vqe_binned = binned_transition_weights(
        E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed,
        E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe,
        pole_tol=pole_tol,
    )

    header = ["pole_position", "ED_total_weight", "VQE_SSVQE_total_weight"]
    data = np.column_stack([centers, ed_binned, vqe_binned])
    _save_csv(csv_path, header, data)

    raw_path = _csv_path_from_fig_path(csv_path, suffix="_raw")
    rows = []

    poles_ed, weights_ed, branch_ed = transition_poles_and_weights(
        E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed
    )
    for idx, (pole, weight, branch) in enumerate(zip(poles_ed, weights_ed, branch_ed)):
        rows.append(["ED", branch, idx, pole, weight])

    poles_vqe, weights_vqe, branch_vqe = transition_poles_and_weights(
        E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe
    )
    for idx, (pole, weight, branch) in enumerate(zip(poles_vqe, weights_vqe, branch_vqe)):
        rows.append(["VQE_SSVQE", branch, idx, pole, weight])

    os.makedirs(os.path.dirname(raw_path) or ".", exist_ok=True)
    with open(raw_path, "w") as f:
        f.write("method,branch,state_index,pole_position,total_weight\n")
        for row in rows:
            f.write(",".join(map(str, row)) + "\n")
    print(f"  Saved raw data: {raw_path}")


def plot_spectral_function(omega, A_k_vqe, A_k_ed, cfg,
                           save_path: str = None, csv_path: str = None):
    apply_thesis_style()
    m  = cfg.model
    gf = cfg.gf
    L  = m.L
    k  = cfg.ssvqe.K_PM

    fig, axes = plt.subplots(L, 1, figsize=(8, 3 * L), sharex=True)
    if L == 1:
        axes = [axes]

    for ki, ax in enumerate(axes):
        kval = 2 * np.pi * ki / L
        k_label = (rf"$k = \frac{{2\pi \cdot {ki}}}{{{L}}} = {kval:.3f}$"
                   if kval > 0 else r"$k = 0$")

        if A_k_ed is not None:
            ax.fill_between(omega, A_k_ed[ki], alpha=0.18, color="#d62728")
            ax.plot(omega, A_k_ed[ki], color="#d62728", lw=1.8,
                    label="ED (exact)", zorder=2)

        ax.plot(omega, A_k_vqe[ki], color="#1f77b4", lw=1.6, ls="--",
                label=rf"VQE+SSVQE ($K={k}$)", zorder=3)

        ax.set_ylabel(LBL_AKW)
        ax.set_title(k_label, fontsize=10, loc="right", pad=3)
        ax.axvline(0, color="gray", lw=0.7, ls=":", alpha=0.5)
        ax.set_ylim(bottom=-0.01)

        if ki == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel(LBL_OMEGA)
    fig.suptitle(
        r"Spectral Function $A(k,\omega)$" + "\n" + model_title_str(cfg),
        fontsize=11, y=1.02
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
        if csv_path is None:
            csv_path = _csv_path_from_fig_path(save_path)
    if csv_path:
        save_spectral_data(omega, A_k_vqe, A_k_ed, csv_path)

    plt.show()
    plt.close()


def plot_transition_amplitudes(A_hole, A_part, E_m1, E_p1, E0,
                               A_hole_ed, A_part_ed, E_m1_ed, E_p1_ed,
                               cfg, save_path: str = None, csv_path: str = None,
                               E0_ed: float = None):
    apply_thesis_style()
    m = cfg.model
    if E0_ed is None:
        E0_ed = E0

    fig, ax = plt.subplots(figsize=(9, 4))

    if A_hole_ed is not None:
        ed_h_w = _weights(A_hole_ed)
        ed_p_w = _weights(A_part_ed)
        ax.scatter(E0_ed - E_m1_ed, ed_h_w, color="#d62728", s=30, alpha=0.3,
                   marker="o", label="ED hole")
        ax.scatter(E_p1_ed - E0_ed, ed_p_w, color="#1f77b4", s=30, alpha=0.3,
                   marker="^", label="ED particle")

    vqe_h_w = _weights(A_hole)
    vqe_p_w = _weights(A_part)
    ax.scatter(E0 - E_m1, vqe_h_w, color="#d62728", s=120,
               marker="o", edgecolors="k", zorder=5, label="VQE+SSVQE hole")
    ax.scatter(E_p1 - E0, vqe_p_w, color="#1f77b4", s=120,
               marker="^", edgecolors="k", zorder=5, label="VQE+SSVQE particle")

    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel(LBL_POLE)
    ax.set_ylabel(LBL_SW)

    param_str = (rf"$U/t={m.U}$" if m.model == "hubbard"
                 else rf"$J/t={m.J:.3f}$")
    ax.set_title(
        rf"Transition Amplitudes --- {m.model.upper()}  $L={m.L}$,  {param_str},  PBC"
    )
    ax.legend(ncol=2)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
        if csv_path is None:
            csv_path = _csv_path_from_fig_path(save_path)
    if csv_path:
        save_transition_data(E0, E_m1, E_p1, A_hole, A_part,
                             E0_ed, E_m1_ed, E_p1_ed, A_hole_ed, A_part_ed,
                             csv_path)

    plt.show()
    plt.close()


def plot_total_transition_amplitudes(E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed,
                                     E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe,
                                     cfg, save_path: str = None, csv_path: str = None,
                                     pole_tol: float = 1e-6, kind: str = "bar"):
    apply_thesis_style()
    m = cfg.model

    centers, ed_binned, vqe_binned = binned_transition_weights(
        E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed,
        E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe,
        pole_tol=pole_tol,
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    if kind == "bar":
        if len(centers) > 1:
            min_spacing = np.min(np.diff(np.sort(centers)))
            width = min(0.18, 0.35 * min_spacing)
        else:
            width = 0.18

        ax.bar(centers - width / 2, ed_binned, width=width,
               color="0.65", edgecolor="0.25", linewidth=0.8,
               label="ED amplitude")
        ax.bar(centers + width / 2, vqe_binned, width=width,
               color="#1f77b4", alpha=0.75, edgecolor="#1f77b4", linewidth=0.8,
               label="VQE+SSVQE amplitude")
    else:
        ax.scatter(centers, ed_binned, color="0.25", s=55, alpha=0.55,
                   marker="o", label="ED amplitude")
        ax.scatter(centers, vqe_binned, color="#1f77b4", s=130,
                   marker="x", linewidths=2.2, zorder=5,
                   label="VQE+SSVQE amplitude")

    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel(LBL_POLE)
    ax.set_ylabel(LBL_SW)

    param_str = (rf"$U/t={m.U}$" if m.model == "hubbard"
                 else rf"$J/t={m.J:.3f}$")
    ax.set_title(
        rf"Binned Total Transition Amplitudes --- {m.model.upper()}  $L={m.L}$,  {param_str},  PBC"
    )
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
        if csv_path is None:
            csv_path = _csv_path_from_fig_path(save_path)
    if csv_path:
        save_total_transition_data(E0_ed, E_hole_ed, E_part_ed, A_hole_ed, A_part_ed,
                                   E0_vqe, E_hole_vqe, E_part_vqe, A_hole_vqe, A_part_vqe,
                                   csv_path, pole_tol=pole_tol)

    plt.show()
    plt.close()


def plot_site_gf(omega, G_site, cfg, save_path: str = None, csv_path: str = None):
    apply_thesis_style()
    m = cfg.model
    L = m.L

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for si in range(min(L, 4)):
        a = -np.imag(G_site[si, si, :]) / np.pi
        axes[0].plot(omega, a, lw=1.5, label=rf"site ${si}$")
    axes[0].set_title(LBL_AII)
    axes[0].set_xlabel(LBL_OMEGA_SHORT)
    axes[0].set_ylabel(LBL_AII)
    axes[0].legend()
    axes[0].axvline(0, color="gray", lw=0.7, ls=":")

    for si in range(min(L - 1, 3)):
        a = -np.imag(G_site[si, si + 1, :]) / np.pi
        axes[1].plot(omega, a, lw=1.5, label=rf"${si},{si+1}$")
    axes[1].set_title(LBL_AIJW)
    axes[1].set_xlabel(LBL_OMEGA_SHORT)
    axes[1].set_ylabel(LBL_AIJW)
    axes[1].legend()
    axes[1].axvline(0, color="gray", lw=0.7, ls=":")

    fig.suptitle(
        rf"Site-space Green's Function --- {m.model.upper()}  $L={m.L}$,  PBC",
        fontsize=12
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
        if csv_path is None:
            csv_path = _csv_path_from_fig_path(save_path)
    if csv_path:
        save_site_gf_data(omega, G_site, csv_path)

    plt.show()
    plt.close()


def plot_sweep_results(sweep_results: list, x_key: str, y_key: str,
                       x_label: str = None, y_label: str = None,
                       save_path: str = None):
    apply_thesis_style()

    xs = [r["params"][x_key] for r in sweep_results]
    ys = [r["metrics"][y_key] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, "o-", lw=1.8, ms=7)
    ax.set_xlabel(x_label or x_key)
    ax.set_ylabel(y_label or y_key)
    ax.set_title(rf"Parameter sweep: {y_label or y_key} vs {x_label or x_key}")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()
    plt.close()


def _total_history_time(info) -> float:
    if info is None:
        return float("nan")
    hist = info.get("history", []) if isinstance(info, dict) else []
    if not hist:
        return float("nan")
    return float(np.sum([float(row.get("time", 0.0)) for row in hist]))


def save_energy_runtime_data(E0_vqe, E0_ed,
                             E_m1, E_p1,
                             E_Nm1_ed, E_Np1_ed,
                             vqe_info, info_Nm1, info_Np1,
                             cfg,
                             csv_base_path: str):
    root, ext = os.path.splitext(csv_base_path)
    if ext.lower() == ".csv":
        base = root
    else:
        base = csv_base_path

    energy_path = base + "_energies.csv"
    runtime_path = base + "_runtimes.csv"
    os.makedirs(os.path.dirname(energy_path) or ".", exist_ok=True)

    E_m1 = np.sort(np.asarray(E_m1, dtype=float))
    E_p1 = np.sort(np.asarray(E_p1, dtype=float))
    E_Nm1_ed = np.sort(np.asarray(E_Nm1_ed, dtype=float))
    E_Np1_ed = np.sort(np.asarray(E_Np1_ed, dtype=float))


    # energies
    rows = []

    def add_energy(method, sector, state_index, energy, reference_energy=np.nan,
                   pole_position=np.nan, note=""):
        err = energy - reference_energy if np.isfinite(reference_energy) else np.nan
        rows.append([
            method, sector, state_index,
            float(energy) if np.isfinite(energy) else np.nan,
            float(reference_energy) if np.isfinite(reference_energy) else np.nan,
            float(err) if np.isfinite(err) else np.nan,
            float(pole_position) if np.isfinite(pole_position) else np.nan,
            note,
        ])

    add_energy("ED", "N", 0, E0_ed, E0_ed, 0.0, "ground")
    add_energy("VQE", "N", 0, E0_vqe, E0_ed, 0.0, "ground")

    for i, E in enumerate(E_Nm1_ed):
        add_energy("ED", "N-1", i, E, np.nan, E0_ed - E, "excited/reference")
    for i, E in enumerate(E_m1):
        ref = E_Nm1_ed[i] if i < len(E_Nm1_ed) else np.nan
        add_energy("SSVQE", "N-1", i, E, ref, E0_vqe - E, "hole/removal")

    for i, E in enumerate(E_Np1_ed):
        add_energy("ED", "N+1", i, E, np.nan, E - E0_ed, "excited/reference")
    for i, E in enumerate(E_p1):
        ref = E_Np1_ed[i] if i < len(E_Np1_ed) else np.nan
        add_energy("SSVQE", "N+1", i, E, ref, E - E0_vqe, "particle/addition")

    with open(energy_path, "w") as f:
        f.write("method,sector,state_index,energy,reference_energy,energy_error,pole_position,note\n")
        for row in rows:
            f.write(",".join(map(str, row)) + "\n")
    print(f"  Saved data: {energy_path}")

    # runtimes
    vqe_time = _total_history_time(vqe_info)
    nm1_time = _total_history_time(info_Nm1)
    np1_time = _total_history_time(info_Np1)

    runtime_rows = [
        ["VQE", "N", vqe_time, len(vqe_info.get("history", [])) if isinstance(vqe_info, dict) else 0, "ground"],
        ["SSVQE", "N-1", nm1_time, len(info_Nm1.get("history", [])) if isinstance(info_Nm1, dict) else 0, "hole/removal"],
        ["SSVQE", "N+1", np1_time, len(info_Np1.get("history", [])) if isinstance(info_Np1, dict) else 0,
         "particle/addition" if len(E_p1) > 0 else "skipped"],
    ]
    total_time = np.nansum([vqe_time, nm1_time, np1_time])
    runtime_rows.append(["TOTAL", "all", total_time, "", "VQE + N-1 SSVQE + N+1 SSVQE"])

    with open(runtime_path, "w") as f:
        f.write("calculation,sector,total_time_seconds,num_restarts,note\n")
        for row in runtime_rows:
            f.write(",".join(map(str, row)) + "\n")
    print(f"  Saved data: {runtime_path}")

    return energy_path, runtime_path
