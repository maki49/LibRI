# LibRI

Read this in other languages: [English](./README.md), [中文](./README.cn.md)


## RI technique

Conventional Density functional theory (DFT) methods are not sufficient to properly describe certain types of binding interactions.
It is often necessary to use higher-level methods like hybrid functionals, random-phase approximation (RPA), GW methods and beyond to accurately treat.
However, the computational cost of these methods are prohibitively expensive.

For local bases, invoking the resolution-of-the-identity (RI) significantly reduces the storage requirement and the computational cost.


## requirements for LibRI

LibRI is a C++ library using RI technique for methods beyond DFT. It is a head-only library.

These are necessary for LibRI:
- C++ compiler, supported C++11 and OpenMP.
- MPI library, used for inter-process communication.
- BLAS and LAPACK libraries, used as backends for Tensor operations.
  > If Math Kernel Library (MKL) is linked as the BLAS and LAPACK backend, it's recommended to define macro `__MKL_RI` before including any LibRI's header file. Some LibRI's functions will be silently substituted with calls to MKL routines.
- [cereal](https://uscilab.github.io/cereal/) library, a head-only library for serialization.
- [LibComm](https://github.com/abacusmodeling/LibComm.git) library, a head-only library for inter-process communication.
- To use GPU or DCU heterogeneous computing, define the `__GPU_RI` macro. You must also select one of the following libraries as the backend:
  - [LibDDLA](https://github.com/userchba/LibDDLA) library, a library for distributed dense linear algebra. Define macro `__DDLA_RI`.
  - [magma](https://gitee.com/linpeize/magma/tree/gemm_vbatched_2) library, a library for linear algebra. We customized the public release to meet the specific requirements of LibRI. Define macro `__MAGMA_RI`.

## Real Γ-point 2D contractions

The 2D interfaces use C++17 and support real FP64 tensors with period
{1, 1, 1} and unrestricted output sectors. Select the same layout and
backend on all ranks of the communicator.

- For general Loop3 contractions, include `<RI/physics/Loop3_2D.h>` and
  construct `RI::Loop3::Contractions(grid, left, right, block_width, gpu)`.
  A block width of zero selects atom pairs. A positive width selects
  scalar block-cyclic SUMMA. `cal_loop3` supports all 18
  `Label::ab_ab` labels. Pass the two coefficient shards followed by
  the two link shards in the order returned by `RI::Loop3::links(label)`.
  The input and output tiles use the atom-pair owners of `grid`.
  Use `grid.distribute` to convert additive native tensor maps to
  owner shards.
- For GW, include `<RI/physics/GW_Loop3_2D.h>` and use
  `RI::GW_BlockCyclic`. Call `use_atom_pairs(ao, aux)` or
  `use_dense_blocks(ao, aux, block_width)` before `set_parallel()`.
  At setup, both GW layouts use the AO and auxiliary sizes to balance the
  W-weighted contractions. They keep the original order unless the estimated
  maximum rank work decreases and the estimated peak W, X and H payloads
  are each no larger. Physical atom IDs and output owners are preserved.
  Call `use_basis_reordering(false)` before `set_parallel()` for the original
  ordering. After setup, `uses_reordered_atoms()` reports the selection.
  Then set C, W and G and call `cal_Sigmas()`.
- For RPA, include `<RI/physics/RPA_Loop3_2D.h>` and use
  `RI::RPA_Loop3_2D`. Call `use_atom_pairs(ao, aux)` and
  `select_layout(block_width)` before `set_parallel()`. A width of
  zero selects atom pairs. A positive width selects block-cyclic SUMMA.
  Then set C and both signed G inputs and call `cal_chi0s()`.

The `ao` and `aux` arguments map atom IDs to their atomic orbital and
auxiliary basis sizes, respectively. Both adapters accept the existing
native tensor maps.

CPU execution is the default. For CUDA or HIP, compile the C++ consumer
with `__GPU_RI` and `__DDLA_RI` and link the corresponding LibDDLA 0.0.7
build. The interfaces are header-only. Pass `true` as the final
argument to `Contractions`, or call `use_gpu()` before `set_parallel()`
on either adapter. Each process must see at least as many devices as
there are MPI ranks on its node.

The standalone MPI tests run on CPUs by default. In a GPU build,
`test_cwcg_dense_blocks` accepts `--gpu-pair` and `--gpu-block`.
`test_atom_pair_2d --gpu` checks χ₀ for both layouts.
