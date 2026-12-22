# GPU Programming

This repository contains assignments, implementations, and a final project developed as part of the **GPU Programming (CS5013)** course at IIT Hyderabad.

The repository focuses on GPU computing using NVIDIA CUDA, exploring parallel algorithms, numerical computations, and GPU performance optimization.

## Repository Structure

```text
GPU_Programming/
│
├── assignments/
│   └── Course assignments and implementations
│
├── project/
│   ├── GEMM_FP32_Nsight_Compute_Reports/
│   ├── JACOBI2D_FP32_Nsight_Compute_Reports/
│   ├── Polybench_GEMM_FP32/
│   ├── Polybench_GEMM_FP64/
│   ├── Polybench_GEMM_TENSOR/
│   ├── Polybench_JACOBI2D_FP32/
│   ├── Polybench_MVT_FP32/
│   └── PROJECT_REPORT.pdf
│
└── README.md
```

## Final Project

The project explores GPU implementations and performance analysis of computational kernels, including:

- **GEMM:** General Matrix Multiplication using FP32, FP64, and Tensor Core implementations.
- **Jacobi 2D:** GPU implementation of the 2D Jacobi iterative stencil computation.
- **MVT:** Matrix Vector Transpose computation.
- **Performance Analysis:** Profiling and analysis using NVIDIA Nsight Compute.

The project includes CUDA implementations, PolyBench GPU-related code, profiling reports, and the final project report.

## Requirements

- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit
- CUDA compiler (`nvcc`)
- NVIDIA Nsight Compute (for performance profiling)

## References

- [NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/)
- [NVIDIA Thrust Library](https://docs.nvidia.com/cuda/archive/12.2.1/thrust/index.html)
- [PolyBench](https://github.com/cavazos-lab/PolyBench-ACC)

## Course

**Course:** GPU Programming  
**Course Code:** CS5013  
**Institution:** Indian Institute of Technology Hyderabad (IITH)

---

*This repository serves as a collection of GPU programming assignments and project work focused on parallel computing and performance optimization.*