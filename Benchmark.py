import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from cg_sequential import load_matrix, load_rhs, build_jacobi, cg_solve
from cg_scipy import run as scipy_run

COLORS = {
    "cg_ours": "#1F497D",
    "jac_ours": "#2E86AB",
    "cg_scipy": "#E84855",
    "jac_scipy": "#F4A261",
    "speedup": "#2E8B57",
    "ideal": "#AAAAAA",
    "eff": "#9B59B6",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    }
)

LEVELS = [1, 2, 3]


# Residual convergence: Our CG vs SciPy CG plot
def plot_residual_convergence(results_seq, results_sp):
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(5 * len(LEVELS), 4), sharey=True)
    fig.suptitle("Residual Convergence — Our CG vs SciPy CG", fontsize=13, y=1.01)

    for ax, lev in zip(axes, LEVELS):
        n = results_seq[lev]["n"]

        ax.semilogy(
            results_seq[lev]["res_cg"],
            color=COLORS["cg_ours"],
            ls="--",
            lw=1.8,
            label="Our CG",
        )
        ax.semilogy(
            results_seq[lev]["res_jac"],
            color=COLORS["jac_ours"],
            ls="--",
            lw=1.8,
            label="Our Jacobi CG",
        )
        ax.semilogy(
            results_sp[lev]["res_cg"],
            color=COLORS["cg_scipy"],
            ls="-",
            lw=1.2,
            alpha=0.7,
            label="SciPy CG",
        )
        ax.semilogy(
            results_sp[lev]["res_jac"],
            color=COLORS["jac_scipy"],
            ls="-",
            lw=1.2,
            alpha=0.7,
            label="SciPy Jacobi CG",
        )

        ax.set_title(f"Level {lev}  (n={n})")
        ax.set_xlabel("Iteration")
        ax.grid(True, which="both", alpha=0.25, ls=":")

    axes[0].set_ylabel("Relative residual  ||r||/||b||")
    axes[0].legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig("fig1_residual_convergence.png", bbox_inches="tight")
    print("Saved: fig1_residual_convergence.png")
    plt.show()


# Iteration counts: CG vs Jacobi CG
def plot_iteration_counts(results_seq):
    """
    Bar chart comparing iteration counts for unpreconditioned vs Jacobi CG.
    Shows the convergence speedup from diagonal preconditioning across levels.
    """
    ns = [results_seq[lev]["n"] for lev in LEVELS]
    it_cg = [results_seq[lev]["it_cg"] for lev in LEVELS]
    it_jac = [results_seq[lev]["it_jac"] for lev in LEVELS]
    labels = [f"Level {lev}\n(n={n})" for lev, n in zip(LEVELS, ns)]

    x = np.arange(len(LEVELS))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(x - w / 2, it_cg, w, label="CG", color=COLORS["cg_ours"])
    ax.bar(x + w / 2, it_jac, w, label="Jacobi CG", color=COLORS["jac_ours"])

    for xi, val in zip(x - w / 2, it_cg):
        ax.text(xi, val + 1, str(val), ha="center", va="bottom", fontsize=9)
    for xi, val in zip(x + w / 2, it_jac):
        ax.text(xi, val + 1, str(val), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Iterations to convergence")
    ax.set_title("CG vs Jacobi CG — Iteration Counts")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, ls=":")
    plt.tight_layout()
    plt.savefig("fig2_iteration_counts.png", bbox_inches="tight")
    print("Saved: fig2_iteration_counts.png")
    plt.show()


# Runtime comparison: Our sequential vs SciPy
def plot_runtime_comparison(results_seq, results_sp):
    ns = [results_seq[lev]["n"] for lev in LEVELS]
    labels = [f"Level {lev}\n(n={n})" for lev, n in zip(LEVELS, ns)]
    x = np.arange(len(LEVELS))
    w = 0.2

    t_our_cg = [results_seq[lev]["t_cg"] for lev in LEVELS]
    t_our_jac = [results_seq[lev]["t_jac"] for lev in LEVELS]
    t_sp_cg = [results_sp[lev]["t_cg"] for lev in LEVELS]
    t_sp_jac = [results_sp[lev]["t_jac"] for lev in LEVELS]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 1.5 * w, t_our_cg, w, label="Our CG", color=COLORS["cg_ours"])
    ax.bar(x - 0.5 * w, t_our_jac, w, label="Our Jacobi CG", color=COLORS["jac_ours"])
    ax.bar(
        x + 0.5 * w, t_sp_cg, w, label="SciPy CG", color=COLORS["cg_scipy"], alpha=0.8
    )
    ax.bar(
        x + 1.5 * w,
        t_sp_jac,
        w,
        label="SciPy Jacobi",
        color=COLORS["jac_scipy"],
        alpha=0.8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wall time (s)")
    ax.set_title("Runtime Comparison — Sequential vs SciPy")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, ls=":")
    plt.tight_layout()
    plt.savefig("fig3_runtime_comparison.png", bbox_inches="tight")
    print("Saved: fig3_runtime_comparison.png")
    plt.show()


# MPI Speedup & Parallel Efficiency
def plot_speedup(mpi_timings: dict):
    if not mpi_timings:
        print("No MPI timing data provided — skipping Figure 4.")
        print("Fill in mpi_timings dict in benchmark.py after running mpiexec.")
        return

    for lev, data in mpi_timings.items():
        procs = sorted(data.keys())
        t1_cg = data[1]["cg"]
        t1_jac = data[1]["jac"]

        sp_cg = [t1_cg / data[p]["cg"] for p in procs]
        sp_jac = [t1_jac / data[p]["jac"] for p in procs]
        ef_cg = [s / p for s, p in zip(sp_cg, procs)]
        ef_jac = [s / p for s, p in zip(sp_jac, procs)]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        fig.suptitle(f"MPI Scalability — Level {lev}", fontsize=13)

        # Speedup
        ax1.plot(procs, procs, color=COLORS["ideal"], ls="--", lw=1.2, label="Ideal")
        ax1.plot(procs, sp_cg, color=COLORS["cg_ours"], marker="o", lw=2, label="CG")
        ax1.plot(
            procs, sp_jac, color=COLORS["jac_ours"], marker="s", lw=2, label="Jacobi CG"
        )
        ax1.set_xlabel("Number of MPI processes")
        ax1.set_ylabel("Speedup  S(p) = T(1)/T(p)")
        ax1.set_title("Speedup")
        ax1.legend()
        ax1.grid(alpha=0.3, ls=":")

        # Parallel efficiency
        ax2.axhline(1.0, color=COLORS["ideal"], ls="--", lw=1.2, label="Ideal (100%)")
        ax2.plot(procs, ef_cg, color=COLORS["cg_ours"], marker="o", lw=2, label="CG")
        ax2.plot(
            procs, ef_jac, color=COLORS["jac_ours"], marker="s", lw=2, label="Jacobi CG"
        )
        ax2.set_xlabel("Number of MPI processes")
        ax2.set_ylabel("Parallel efficiency  E(p) = S(p)/p")
        ax2.set_title("Parallel Efficiency")
        ax2.set_ylim(0, 1.1)
        ax2.legend()
        ax2.grid(alpha=0.3, ls=":")

        plt.tight_layout()
        fname = f"fig4_speedup_level{lev}.png"
        plt.savefig(fname, bbox_inches="tight")
        print(f"Saved: {fname}")
        plt.show()


if __name__ == "__main__":

    print("=" * 55)
    print("  Running sequential CG ...")
    print("=" * 55)
    results_seq = {}
    for lev in LEVELS:
        from cg_sequential import run as seq_run

        break
    from cg_sequential import run as seq_run

    results_seq = seq_run(LEVELS)

    print("\n" + "=" * 55)
    print("  Running SciPy CG ...")
    print("=" * 55)
    results_sp = scipy_run(LEVELS)

    plot_residual_convergence(results_seq, results_sp)
    plot_iteration_counts(results_seq)
    plot_runtime_comparison(results_seq, results_sp)
    mpi_timings = {
        1: {
            1: {"cg": 3.7044, "jac": 1.2246},
            2: {"cg": 2.6268, "jac": 0.8352},
            4: {"cg": 3.1283, "jac": 1.3978},
            8: {"cg": 4.0679, "jac": 1.7120},
        }
    }
    plot_speedup(mpi_timings)
