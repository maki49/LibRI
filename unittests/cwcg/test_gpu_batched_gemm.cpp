#include <RI/ri/gpu/GPU_Batched_Gemm.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using namespace RI;
constexpr int count = 6, m = 3, n = 2, k = 4;

template<class T>
struct Device {
    T* pointer = nullptr;
    GPU_Backend::Queue queue;
    Device(std::size_t size, GPU_Backend::Queue owner) : queue(owner) {
        GPU_Backend::allocate(&pointer, size, queue);
    }
    ~Device() { GPU_Backend::free(pointer, queue); }
};

template<class T>
void upload(Device<T>& device, const std::vector<T>& values) {
    GPU_Backend::upload(values.size(), values.data(), device.pointer, device.queue);
    GPU_Backend::sync(device.queue);
}

double compare(Device<double>& device, const std::vector<double>& expected) {
    std::vector<double> actual(expected.size());
    GPU_Backend::download(actual.size(), device.pointer, actual.data(), device.queue);
    GPU_Backend::sync(device.queue);
    double maximum = 0.;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) throw std::runtime_error("Nonfinite batch output");
        maximum = std::max(maximum, std::abs(actual[i] - expected[i]));
    }
    if (maximum > 1e-10) throw std::runtime_error("Batch differs from CPU reference");
    return maximum;
}

void check(GPU_Backend::Queue queue, bool mixed, bool left,
           const std::array<int, count>& slots, const char* layout,
           bool single_disjoint, bool segment_disjoint) {
    Dim_mnk first, second;
    Device<double> aa(count*m*(k+1), queue), bb(count*n*(k+1), queue);
    Device<double> ff(count*9, queue), tt(2*m*n, queue), cc(count*m*n, queue);
    Device<double*> a(count, queue), b(count, queue), f(count, queue);
    Device<double*> tmp(count, queue), dest(count, queue);
    std::vector<double> A(count*m*(k+1)), B(count*n*(k+1)), F(count*9);
    const std::vector<double> seed(count*m*n, .125);
    auto single = seed;
    auto two_stage = seed;
    std::vector<double*> ap, bp, fp, tp, cp;
    std::vector<std::size_t> offsets;
    for (int s = 0; s < count; ++s) {
        const int inner = k + (mixed && s == 2);
        first.input(m, n, inner);
        second.input(m, n, left ? n : m);
        for (int i = 0; i < m*inner; ++i) A[s*m*(k+1)+i] = .2*(s+1) + .03*i;
        for (int i = 0; i < n*inner; ++i) B[s*n*(k+1)+i] = .3*(s-1) - .1*i;
        for (int i = 0; i < 9; ++i) F[s*9+i] = .1*i - .15*s;
        ap.push_back(aa.pointer + s*m*(k+1));
        bp.push_back(bb.pointer + s*n*(k+1));
        fp.push_back(ff.pointer + s*9);
        tp.push_back(tt.pointer + (s%2)*m*n);
        const std::size_t offset = slots[s]*m*n;
        cp.push_back(cc.pointer + offset);
        offsets.push_back(offset);

        double local[m*n] = {};
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                for (int h = 0; h < inner; ++h)
                    local[i*n+j] += A[s*m*(k+1)+i*inner+h] * B[s*n*(k+1)+j*inner+h];
                single[offset+i*n+j] += local[i*n+j];
            }
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                for (int h = 0; h < (left ? n : m); ++h)
                    two_stage[offset+i*n+j] += left
                        ? local[i*n+h] * F[s*9+h*n+j]
                        : F[s*9+i*m+h] * local[h*n+j];
    }
    upload(aa,A); upload(bb,B); upload(ff,F);
    upload(a,ap); upload(b,bp); upload(f,fp); upload(tmp,tp); upload(dest,cp);
    first.upload(queue);
    second.upload(queue);

    GPU_Batched_Gemm::FixedBatch batch(false, 1);
    upload(cc, seed);
    GPU_Batched_Gemm::gemm(batch, GPU_Backend::NoTrans, GPU_Backend::Trans,
        first, 1., a.pointer, b.pointer, 1., dest.pointer, offsets, queue);
    if (batch.used != (!mixed && single_disjoint))
        throw std::runtime_error("Unexpected single-stage dispatch");
    const auto single_error = compare(cc, single);

    upload(cc, seed);
    GPU_Batched_Gemm::gemm2(batch, GPU_Backend::NoTrans, GPU_Backend::Trans,
        first, 1., a.pointer, b.pointer, 0., tmp.pointer,
        GPU_Backend::NoTrans, GPU_Backend::NoTrans,
        second, 1., f.pointer, 1., dest.pointer, left, offsets, {2,2,2}, queue);
    if (batch.used != (!mixed && segment_disjoint))
        throw std::runtime_error("Unexpected two-stage dispatch");
    const auto two_error = compare(cc, two_stage);
    std::printf("PASS %s mixed=%d left=%d max_abs_error=%.17g\n",
                layout, int(mixed), int(left), std::max(single_error, two_error));
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    try {
        RI::GPU_Backend::Context context(MPI_COMM_WORLD);
        for (bool mixed : {false, true})
            for (bool left : {false, true}) {
                check(context.queue(), mixed, left, {0,1,2,3,4,5}, "disjoint", true, true);
                check(context.queue(), mixed, left, {0,1,0,1,0,1}, "shared_across_segments", false, true);
                check(context.queue(), mixed, left, {0,0,0,0,0,0}, "shared_within_segment", false, false);
            }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    MPI_Finalize();
}
