import numpy as np
from scipy.sparse import csr_matrix
from mpi4py import MPI
import time


# Data loading (rank 0 only, then broadcast)
def load_and_broadcast(level: int, comm: MPI.Comm):
    rank = comm.Get_rank()

    if rank == 0:
        loaded = np.load(f"A_box_level{level}.npz")
        A = csr_matrix(
            (loaded["data"], loaded["indices"], loaded["indptr"]),
            shape=tuple(loaded["shape"]),
        )
        b = np.load(f"b_box_level{level}.npy").astype(np.float64)
        data = np.ascontiguousarray(A.data, dtype=np.float64)
        indices = np.ascontiguousarray(A.indices, dtype=np.int32)
        indptr = np.ascontiguousarray(A.indptr, dtype=np.int32)
        shape = A.shape
    else:
        data = indices = indptr = shape = b = None

    # broadcast shapes first, then arrays
    shape = comm.bcast(shape, root=0)
    data_len = comm.bcast(len(data) if rank == 0 else None, root=0)
    indices_len = comm.bcast(len(indices) if rank == 0 else None, root=0)
    indptr_len = comm.bcast(len(indptr) if rank == 0 else None, root=0)
    b_len = comm.bcast(len(b) if rank == 0 else None, root=0)

    if rank != 0:
        data = np.empty(data_len, dtype=np.float64)
        indices = np.empty(indices_len, dtype=np.int32)
        indptr = np.empty(indptr_len, dtype=np.int32)
        b = np.empty(b_len, dtype=np.float64)

    comm.Bcast(data, root=0)
    comm.Bcast(indices, root=0)
    comm.Bcast(indptr, root=0)
    comm.Bcast(b, root=0)

    A = csr_matrix((data, indices, indptr), shape=shape)
    return A, b


def row_distribution(n: int, rank: int, size: int):
    base = n // size
    extra = n % size
    if rank < extra:
        local_n = base + 1
        start_row = rank * local_n
    else:
        local_n = base
        start_row = extra * (base + 1) + (rank - extra) * base
    return start_row, start_row + local_n, local_n


def sizes_and_displs(n: int, size: int):
    base = n // size
    extra = n % size
    sizes = np.array([base + 1 if r < extra else base for r in range(size)], dtype=int)
    displs = np.concatenate(([0], np.cumsum(sizes[:-1])))
    return sizes, displs


def distribute_matrix(A_csr: csr_matrix, rank: int, size: int):
    n = A_csr.shape[0]
    start_row, end_row, local_n = row_distribution(n, rank, size)

    ds = A_csr.indptr[start_row]
    de = A_csr.indptr[end_row]
    ip = A_csr.indptr[start_row : end_row + 1] - A_csr.indptr[start_row]

    A_local = csr_matrix(
        (A_csr.data[ds:de], A_csr.indices[ds:de], ip), shape=(local_n, A_csr.shape[1])
    )
    return A_local, start_row, end_row, local_n


def scatter_vector(b_global: np.ndarray, sizes, displs, rank: int, comm: MPI.Comm):
    b_local = np.empty(sizes[rank], dtype=np.float64)
    if rank == 0:
        sendbuf = [
            np.ascontiguousarray(b_global, dtype=np.float64),
            sizes,
            displs,
            MPI.DOUBLE,
        ]
    else:
        sendbuf = None
    comm.Scatterv(sendbuf, b_local, root=0)
    return b_local


def gather_vector(local_x: np.ndarray, sizes, displs, comm: MPI.Comm):
    """Allgatherv: assemble full vector from all ranks."""
    total_n = int(displs[-1] + sizes[-1])
    full_x = np.empty(total_n, dtype=np.float64)
    comm.Allgatherv(local_x, [full_x, sizes, displs, MPI.DOUBLE])
    return full_x


def parallel_dot(x_local: np.ndarray, y_local: np.ndarray, comm: MPI.Comm) -> float:
    return comm.allreduce(np.dot(x_local, y_local), op=MPI.SUM)


def parallel_norm(x_local: np.ndarray, comm: MPI.Comm) -> float:
    """Global Euclidean norm via allreduce."""
    return np.sqrt(comm.allreduce(np.dot(x_local, x_local), op=MPI.SUM))


# Jacobi preconditioner
def build_jacobi(A_csr: csr_matrix, comm: MPI.Comm):
    rank = comm.Get_rank()
    if rank == 0:
        D_inv = 1.0 / A_csr.diagonal()
        D_inv[np.abs(D_inv) > 1e12] = 1.0
    else:
        D_inv = None
    D_inv = comm.bcast(D_inv, root=0)
    return lambda v_full: D_inv * v_full


# MPI-parallel CG solver
def cg_solve_mpi(
    A_csr: csr_matrix,
    b_global: np.ndarray,
    comm: MPI.Comm,
    M=None,
    tol: float = 1e-8,
    maxiter: int = 10000,
):
    rank = comm.Get_rank()
    size = comm.Get_size()
    n = A_csr.shape[0]

    A_local, _, _, local_n = distribute_matrix(A_csr, rank, size)
    sizes, displs = sizes_and_displs(n, size)
    b_local = scatter_vector(b_global, sizes, displs, rank, comm)

    x_local = np.zeros(local_n, dtype=np.float64)
    x_full = gather_vector(x_local, sizes, displs, comm)

    r_local = b_local - A_local @ x_full

    if M is None:
        z_local = r_local.copy()
    else:
        r_full = gather_vector(r_local, sizes, displs, comm)
        z_local = scatter_vector(M(r_full), sizes, displs, rank, comm)

    p_local = z_local.copy()
    rz_old = parallel_dot(r_local, z_local, comm)
    b_norm = parallel_norm(b_local, comm)

    if b_norm == 0:
        return gather_vector(x_local, sizes, displs, comm), 0, [0.0]

    res_hist = [parallel_norm(r_local, comm) / b_norm]

    for k in range(maxiter):
        # SpMV: need full p on every rank
        p_full = gather_vector(p_local, sizes, displs, comm)
        Ap_local = A_local @ p_full  # local rows of A @ p

        pAp = parallel_dot(p_local, Ap_local, comm)
        if abs(pAp) < 1e-30:
            break
        alpha = rz_old / pAp

        x_local += alpha * p_local
        r_local -= alpha * Ap_local

        res = parallel_norm(r_local, comm) / b_norm
        res_hist.append(res)
        if res < tol:
            break

        if M is None:
            z_local = r_local.copy()
        else:
            r_full = gather_vector(r_local, sizes, displs, comm)
            z_local = scatter_vector(M(r_full), sizes, displs, rank, comm)

        rz_new = parallel_dot(r_local, z_local, comm)
        beta = rz_new / rz_old
        p_local = z_local + beta * p_local
        rz_old = rz_new

    x_sol = gather_vector(x_local, sizes, displs, comm)
    return x_sol, len(res_hist) - 1, res_hist


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    levels = [1, 2, 3]

    for lev in levels:
        A, b = load_and_broadcast(lev, comm)
        n = A.shape[0]

        if rank == 0:
            print(f"\n--- Level {lev}  (n={n}, nnz={A.nnz}, procs={size}) ---")

        # Unpreconditioned CG
        comm.Barrier()
        t0 = MPI.Wtime()
        x_cg, it_cg, res_cg = cg_solve_mpi(A, b, comm, M=None, tol=1e-8)
        t_cg = MPI.Wtime() - t0

        # Jacobi-preconditioned CG
        M_jac = build_jacobi(A, comm)
        comm.Barrier()
        t0 = MPI.Wtime()
        x_jac, it_jac, res_jac = cg_solve_mpi(A, b, comm, M=M_jac, tol=1e-8)
        t_jac = MPI.Wtime() - t0

        if rank == 0:
            print(
                f"  CG        : iters={it_cg:5d},  time={t_cg:.4f}s,  "
                f"final_res={res_cg[-1]:.2e}"
            )
            print(
                f"  Jacobi CG : iters={it_jac:5d},  time={t_jac:.4f}s,  "
                f"final_res={res_jac[-1]:.2e}"
            )


if __name__ == "__main__":
    main()
