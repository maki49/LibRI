#pragma once

#if defined(RI_ORIGINAL_CWCG_GPU) && !defined(RI_GPU_BATCHED_GEMM)
#define RI_GPU_BATCHED_GEMM
#endif

#if defined(RI_GPU_BATCHED_GEMM) && !defined(__DDLA_RI)
#error "The fixed-size GPU batch path requires LibDDLA"
#endif

#include "Dim.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace RI { namespace GPU_Batched_Gemm {
#ifdef RI_GPU_BATCHED_GEMM
struct Shape { int m,n,k; };

inline int configured_mode() {
    const char* option = std::getenv("LIBRI_GPU_BATCHED_GEMM_MODE");
    if (!option) option = std::getenv("LIBRI_LEGACY_CWCG_KERNEL");
    if (!option || std::strcmp(option, "uniform") == 0) return 1;
    if (std::strcmp(option, "baseline") == 0) return 0;
    throw std::invalid_argument("LIBRI_GPU_BATCHED_GEMM_MODE expects uniform or baseline");
}

// The queue and packed tile pointers belong to the original LibRI execution plan.
struct FixedBatch {
    explicit FixedBatch(bool tuned_gw, int mode = configured_mode())
        : tuned_gw(tuned_gw), uniform_mode(mode != 0) {
        if (tuned_gw) {
            if (const char* option = std::getenv("LIBRI_ORIGINAL_CWCG_MASK"))
                mask = std::stoul(option, nullptr, 0);
            timing = std::getenv("LIBRI_ORIGINAL_CWCG_TIMING") != nullptr;
        }
    }
    bool select(int id) {
        stage = id;
        used = false;
        if (timing && stage >= 0) start = MPI_Wtime();
        return uniform_mode && (!tuned_gw || stage < 0 || (stage < 8 && (mask & (1u << stage))));
    }
    void record() const {
        if (timing && stage >= 0)
            std::fprintf(stderr, "OriginalCWCG stage %d uniform %d seconds %.7f\n",
                         stage, static_cast<int>(used), MPI_Wtime() - start);
    }
    bool used = false;
private:
    bool tuned_gw;
    bool uniform_mode;
    unsigned long mask = 139;
    bool timing = false;
    int stage = -1;
    double start = 0;
};
inline bool uniform(const Dim_mnk& dims,int count,Shape& d) {
    d={dims.m.uniform_extent(count),dims.n.uniform_extent(count),dims.k.uniform_extent(count)};
    return d.m>0 && d.n>0 && d.k>0;
}

// These offsets come from the host packing plan. Distinct offsets identify
// disjoint output tiles, while repeated offsets accumulate into the same tile.
inline bool disjoint_outputs(const std::vector<std::size_t>& offsets,
                             std::size_t first, std::size_t count) {
    if (count < 2) return true;
    std::unordered_set<std::size_t> seen;
    for (std::size_t i = first; i < first + count; ++i)
        if (!seen.insert(offsets[i]).second) return false;
    return true;
}

inline bool disjoint_segments(const std::vector<std::size_t>& offsets,
                              const std::vector<GPU_Backend::Int>& segments) {
    std::size_t first = 0;
    for (auto size : segments) {
        if (size <= 0 || static_cast<std::size_t>(size) > offsets.size() - first ||
            !disjoint_outputs(offsets, first, size))
            return false;
        first += size;
    }
    return first == offsets.size();
}

inline void fixed_gemm(Shape dims, GPU_Backend::Transpose ta, GPU_Backend::Transpose tb,
                       double alpha, const double* const* a, const double* const* b,
                       double beta, double** c, int count, GPU_Backend::Queue queue) {
    // LibRI's packed matrices are row-major. LibDDLA uses column-major.
    ddla::gemmBatched(queue, tb, ta, dims.n, dims.m, dims.k, alpha,
                      b, tb == GPU_Backend::NoTrans ? dims.n : dims.k,
                      a, ta == GPU_Backend::NoTrans ? dims.k : dims.m,
                      beta, c, dims.n, count);
}
#else
struct FixedBatch {
    void record() const {}
};
#endif

template<class T>
void gemm([[maybe_unused]] FixedBatch& fast,GPU_Backend::Transpose ta,GPU_Backend::Transpose tb,Dim_mnk& dims,
          T alpha,const T* const* a,const T* const* b,T beta,T** c,
          const std::vector<std::size_t>& output_offsets, GPU_Backend::Queue q,
          [[maybe_unused]] int stage = -1) {
    const int count = static_cast<int>(output_offsets.size());
#ifdef RI_GPU_BATCHED_GEMM
    const bool enabled = fast.select(stage);
    if constexpr(std::is_same_v<T,double>) {
        Shape d;
        if (enabled && count > 0 && alpha == 1 && beta == 1 &&
            uniform(dims, count, d) && disjoint_outputs(output_offsets, 0, count)) {
            fixed_gemm(d, ta, tb, alpha, a, b, beta, c, count, q);
            fast.used = true;
            return;
        }
    }
#endif
    GPU_Backend::gemmVbatched(ta,tb,dims.m.data(),dims.n.data(),dims.k.data(),alpha,a,b,beta,c,count,q);
}
template<class T>
void gemm2([[maybe_unused]] FixedBatch& fast,GPU_Backend::Transpose ta,GPU_Backend::Transpose tb,Dim_mnk& first,
           T alpha,const T* const* a,const T* const* b,T beta,T** tmp,
           GPU_Backend::Transpose tu,GPU_Backend::Transpose tv,Dim_mnk& second,
           T alpha2,const T* const* ab,T beta2,T** dest,bool left,
           const std::vector<std::size_t>& output_offsets,
           const std::vector<GPU_Backend::Int>& segments,GPU_Backend::Queue q,
           [[maybe_unused]] int stage = -1) {
    const int count = static_cast<int>(output_offsets.size());
#ifdef RI_GPU_BATCHED_GEMM
    const bool enabled = fast.select(stage);
    if constexpr(std::is_same_v<T,double>) {
        Shape d,e;
        if(enabled && count>0 && alpha==1 && beta==0 && alpha2==1 && beta2==1 &&
           uniform(first,count,d) && uniform(second,count,e) && disjoint_segments(output_offsets, segments)) {
            int off=0;
            for(int size:segments) {
                // The temporary aliases across segments. Complete both products in sequence.
                fixed_gemm(d, ta, tb, alpha, a + off, b + off, beta, tmp + off, size, q);
                const double* const* u=left?tmp+off:ab+off;
                const double* const* v=left?ab+off:tmp+off;
                fixed_gemm(e, tu, tv, alpha2, u, v, beta2, dest + off, size, q);
                off+=size;
            }
            fast.used = true;
            return;
        }
    }
#endif
    GPU_Backend::gemmVbatched2s(ta,tb,first.m.data(),first.n.data(),first.k.data(),alpha,a,b,beta,tmp,
        tu,tv,second.m.data(),second.n.data(),second.k.data(),alpha2,ab,beta2,dest,left,count,segments,q);
}
} }
