import time
import numpy as np
from scipy.sparse import csr_matrix


def load_matrix(level: int) -> csr_matrix:
    """Load CSR matrix for a given FEniCSx Poisson mesh level."""
    loaded = np.load(f"A_box_level{level}.npz")
    return csr_matrix(
        (loaded["data"], loaded["indices"], loaded["indptr"]),
        shape=tuple(loaded["shape"]),
    )


def load_rhs(level: int) -> np.ndarray:
    """Load RHS vector for a given mesh level."""
    return np.load(f"b_box_level{level}.npy").astype(np.float64)


def build_jacobi(A: csr_matrix):
    D_inv = 1.0 / A.diagonal()
    D_inv[np.abs(D_inv) > 1e12] = 1.0  # guard against near-zero diagonals
    return lambda v: D_inv * v


def cg_solve(
    A: csr_matrix,
    b: np.ndarray,
    M=None,
    x0=None,
    tol: float = 1e-8,
    maxiter: int = 10000,
):
    x = np.zeros_like(b) if x0 is None else x0.copy()

    r = b - A @ x
    z = r.copy() if M is None else M(r)
    p = z.copy()

    rz_old = np.dot(r, z)
    b_norm = np.linalg.norm(b)
    if b_norm == 0:
        return x, 0, [0.0]

    res_hist = [np.linalg.norm(r) / b_norm]

    for k in range(maxiter):
        Ap = A @ p
        alpha = rz_old / np.dot(p, Ap)
        x += alpha * p
        r -= alpha * Ap

        res = np.linalg.norm(r) / b_norm
        res_hist.append(res)
        if res < tol:
            return x, k + 1, res_hist

        z = r.copy() if M is None else M(r)
        rz_new = np.dot(r, z)
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    return x, maxiter, res_hist


def run(levels=(1, 2, 3)):
    results = {}

    for lev in levels:
        A = load_matrix(lev)
        b = load_rhs(lev)
        n = A.shape[0]
        print(f"\n--- Level {lev}  (n={n}, nnz={A.nnz}) ---")

        t0 = time.perf_counter()
        x_cg, it_cg, res_cg = cg_solve(A, b, M=None, tol=1e-8)
        t_cg = time.perf_counter() - t0
        print(
            f"  CG          : iters={it_cg:5d},  time={t_cg:.4f}s,  "
            f"final_res={res_cg[-1]:.2e}"
        )

        M_jac = build_jacobi(A)
        t0 = time.perf_counter()
        x_jac, it_jac, res_jac = cg_solve(A, b, M=M_jac, tol=1e-8)
        t_jac = time.perf_counter() - t0
        print(
            f"  Jacobi CG   : iters={it_jac:5d},  time={t_jac:.4f}s,  "
            f"final_res={res_jac[-1]:.2e}"
        )

        results[lev] = {
            "n": n,
            "nnz": A.nnz,
            "it_cg": it_cg,
            "t_cg": t_cg,
            "res_cg": res_cg,
            "it_jac": it_jac,
            "t_jac": t_jac,
            "res_jac": res_jac,
        }

    return results


if __name__ == "__main__":
    run()
