import time
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg


def load_matrix(level: int) -> csr_matrix:
    loaded = np.load(f"A_box_level{level}.npz")
    return csr_matrix(
        (loaded["data"], loaded["indices"], loaded["indptr"]),
        shape=tuple(loaded["shape"]),
    )


def load_rhs(level: int) -> np.ndarray:
    return np.load(f"b_box_level{level}.npy").astype(np.float64)


def run(levels=(1, 2, 3)):
    results = {}

    for lev in levels:
        A = load_matrix(lev)
        b = load_rhs(lev)
        n = A.shape[0]
        print(f"\n--- Level {lev}  (n={n}, nnz={A.nnz}) ---")

        residuals_cg = []

        def callback_cg(xk):
            r = b - A @ xk
            residuals_cg.append(np.linalg.norm(r) / np.linalg.norm(b))

        t0 = time.perf_counter()
        x_cg, info_cg = cg(
            A,
            b,
            x0=np.zeros_like(b),
            rtol=1e-8,
            atol=0.0,
            maxiter=10000,
            M=None,
            callback=callback_cg,
        )
        t_cg = time.perf_counter() - t0
        print(
            f"  CG        : iters={len(residuals_cg):5d},  time={t_cg:.4f}s,  "
            f"info={info_cg},  final_res={residuals_cg[-1]:.2e}"
        )
        D_inv = 1.0 / A.diagonal()
        D_inv[np.abs(D_inv) > 1e12] = 1.0
        M_jac = diags(D_inv)

        residuals_jac = []

        def callback_jac(xk):
            r = b - A @ xk
            residuals_jac.append(np.linalg.norm(r) / np.linalg.norm(b))

        t0 = time.perf_counter()
        x_jac, info_jac = cg(
            A,
            b,
            x0=np.zeros_like(b),
            rtol=1e-8,
            atol=0.0,
            maxiter=10000,
            M=M_jac,
            callback=callback_jac,
        )
        t_jac = time.perf_counter() - t0
        print(
            f"  Jacobi CG : iters={len(residuals_jac):5d},  time={t_jac:.4f}s,  "
            f"info={info_jac},  final_res={residuals_jac[-1]:.2e}"
        )

        results[lev] = {
            "n": n,
            "nnz": A.nnz,
            "it_cg": len(residuals_cg),
            "t_cg": t_cg,
            "res_cg": residuals_cg,
            "it_jac": len(residuals_jac),
            "t_jac": t_jac,
            "res_jac": residuals_jac,
        }

    return results


if __name__ == "__main__":
    run()
