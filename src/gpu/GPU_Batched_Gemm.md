# Enabling fixed-size GPU contraction batches

Use LibDDLA 0.0.7 with its CUDA or HIP backend. Compile the consumer in
C++17 with `__GPU_RI`, `__DDLA_RI`, and `RI_GPU_BATCHED_GEMM`, and link
LibDDLA as for the ordinary GPU route. The dispatcher is header-only.
The old `RI_ORIGINAL_CWCG_GPU` build flag is also accepted.
Select the ordinary GPU route with `gw.lri.cal_mode = RI::LRI_Cal_Mode::GPU`.

Uniform FP64 batches in the original GPU loop can call
`ddla::gemmBatched` on the LibRI queue. LibDDLA selects cuBLAS or
hipBLAS. LibRI checks the host-side output offsets before dispatch.
Fixed-size batches write directly to disjoint output tiles. Two-stage
batches may revisit output tiles in later workspace segments, which run
in order on the same device stream. Repeated destinations within one
batch or segment, variable sizes, and other types use the existing
variable-size routines. The four-label GW workflow retains mask 139
(stages 0, 1, 3 and 7). Other workflows select by batch shape and
output offsets.

The original GPU loop packs transposed coefficient rows directly into the
upload buffer when resident inputs are disabled. The default intermediate
workspace target is 512 MiB per rank for all contractions that allocate
it. Individual intermediates can exceed that target within the 5 GiB
limit. `LIBRI_GPU_WORKSPACE_MIB` overrides the target in MiB (1–5120).
The older `LIBRI_LEGACY_CWCG_WORKSPACE_MIB` variable is a fallback.

To select baseline GEMM dispatch and the historical workspace target, set
both controls on all ranks. The older `LIBRI_LEGACY_CWCG_KERNEL` mode
variable remains accepted as a fallback.

```sh
export LIBRI_GPU_BATCHED_GEMM_MODE=baseline
export LIBRI_GPU_WORKSPACE_MIB=5120
```

The tests under `unittests/cwcg/` cover coefficient packing, fixed-size
batches, mixed sizes, and shared outputs.
