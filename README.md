# MPI-Based Conjugate Gradient Solver for Sparse FEM Systems

**Course:** HPC & Modern Architectures — MSc Applied Computer Science  
**Author:** Top David Thiec Koryom  
**Date:** May 2026

## Project Overview
Performance analysis of MPI-parallel Conjugate Gradient (CG) solvers
for large sparse symmetric positive definite (SPD) systems arising from
FEM discretization of the 2D Poisson equation using FEniCSx.

## Repository Structure
 cg_sequential.py   # Custom sequential CG (unpreconditioned + Jacobi)
├── cg_mpi.py          # MPI-parallel CG (unpreconditioned + Jacobi)
├── cg_scipy.py        # SciPy reference baseline
├── benchmark.py       # All comparison plots and speedup analysis
└── figures/           # Generated benchmark plots
## Requirements
```bash
conda install numpy scipy matplotlib mpi4py -y
```

## How to Run

### Sequential
```bash
python cg_sequential.py
```

### SciPy baseline
```bash
python cg_scipy.py
```

### MPI parallel (scale up processes)
```bash
mpiexec -n 1 python cg_mpi.py
mpiexec -n 2 python cg_mpi.py
mpiexec -n 4 python cg_mpi.py
mpiexec -n 8 python cg_mpi.py
```

### Generate all benchmark plots
```bash
python benchmark.py
```

## Key Results
- Jacobi preconditioning reduced iterations from 711 to 193 at Level 1 (n=178,455)
- MPI speedup peaks at 2 processes; degrades beyond that due to Allgatherv overhead
- Jacobi CG shows worse parallel efficiency above 2 processes due to extra
  collective calls per preconditioner application — a key finding of this study
- SciPy runtime comparison is affected by callback overhead (extra SpMV per iteration)

## Figures
| Figure | Description |
|--------|-------------|
| fig1_residual_convergence.png | Our CG vs SciPy — residual curves |
| fig2_iteration_counts.png | CG vs Jacobi CG iteration counts |
| fig3_runtime_comparison.png | Sequential vs SciPy runtime |
| fig4_speedup_level1.png | MPI speedup and parallel efficiency |

- SciPy runtime comparison is affected by callback overhead (extra SpMV per iteration)

## Figures
| Figure | Description |
|--------|-------------|
| fig1_residual_convergence.png | Our CG vs SciPy — residual curves |
| fig2_iteration_counts.png | CG vs Jacobi CG iteration counts |
| fig3_runtime_comparison.png | Sequential vs SciPy runtime |
| fig4_speedup_level1.png | MPI speedup and parallel efficiency |
