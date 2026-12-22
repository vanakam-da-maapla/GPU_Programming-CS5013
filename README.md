# CUDA Kernel Optimization: Warp Specialization on NVIDIA GPUs

When does splitting a thread block into "data loading" warps and "compute" warps actually make a kernel faster? This repository tests that on PolyBench kernels, using Nsight Compute to explain the results.

Coursework for **CS5013: GPU Programming**, IIT Hyderabad.

## Highlights
| Kernel (FP32 unless noted) | Result | GPU |
|---|---|---|
| Jacobi 2D, pointer swapping | ~2x over baseline at 8192 | RTX 5060 Ti |
| GEMM, shared-memory tiling | 4.8x over baseline at 8192 | RTX 5060 Ti |
| MVT, warp specialization (matrix + vector) | up to ~1.5x over baseline | RTX 5050 |

**Key finding:** warp specialization is not automatically faster. For GEMM and Jacobi 2D it trailed the simpler alternative. In GEMM FP32 and Jacobi 2D, the report links this to loader warps waiting idle while data was already served from L2 cache.

## Team and contributions
| Kernel | Author(s), as listed in the report |
|---|---|
| GEMM FP32 | M A Muneeb |
| GEMM Tensor Core | Shanmugavignesh |
| MVT | Shanmugavignesh, Chandramauli Agrawal |
| Jacobi 2D | M A Muneeb, Shanmugavignesh |

## Contents
- [`project/`](project/): kernels, benchmark scripts, CSV results, Nsight reports
- [`project/PROJECT_REPORT.pdf`](project/PROJECT_REPORT.pdf): full analysis

## Assignments
| # | Topic | What it covers | Concepts |
|---|---|---|---|
| 0 | [CUDA basics](assignments/assignment_0_simple_cuda/) | Hello World and array squaring kernels | Kernel launch |
| 1 | [Matrix multiply and transpose](assignments/assignment_1_matrix_mul/) | 1D and 2D launches, then tiled versions; includes a report on block configurations | Thread blocks, shared memory, tiling |
| 2 | [Parallel radix sort](assignments/assignment_2_sorting/) | 4-bit digit passes: histogram, prefix sum, reorder | Atomics, prefix sums, shared memory |
| 3 | [Breadth-first search on a k-NN graph](assignments/assignment_3%28BFS%29/) | Baseline, CUDA Streams and CUDA Graphs variants (only the instructions are in the repo at present) | Concurrency, task graphs |

## Run
Needs an NVIDIA GPU, CUDA Toolkit and `nvcc`. Set `-arch` in the Makefile to match your GPU (GEMM FP32 uses `sm_120`).
```bash
cd project/Polybench_GEMM_FP32
chmod +x run.sh && ./run.sh
```

**Skills:** CUDA, shared-memory tiling, warp specialization, Tensor Cores, Nsight Compute profiling
