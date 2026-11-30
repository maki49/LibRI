// Six ranks exercise the bounded pairwise path when every sender targets rank 0.
#include <RI/physics/BlockCyclic_Matrix.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__GPU_RI) && defined(__DDLA_RI)
namespace {

double check_product(const RI::BlockCyclic::Layout& layout,
                     RI::BlockCyclic::detail::GPUSummaWorkspace& workspace,
                     int m, int n, int k, double beta) {
    using RI::BlockCyclic::Matrix;
    Matrix a(layout, m, k), b(layout, k, n), c(layout, m, n);
    const auto left = [](std::size_t i, std::size_t p) { return (0.1 + i) / (1 + p); };
    const auto right = [](std::size_t p, std::size_t j) { return (0.3 + j) / (1 + p); };
    const auto initial = [](std::size_t i, std::size_t j) { return 0.22 + i - 0.1*j; };
    for (std::size_t i = 0; i < a.local_rows(); ++i)
        for (std::size_t j = 0; j < a.local_cols(); ++j)
            a.local(i,j) = left(a.global_row(i), a.global_col(j));
    for (std::size_t i = 0; i < b.local_rows(); ++i)
        for (std::size_t j = 0; j < b.local_cols(); ++j)
            b.local(i,j) = right(b.global_row(i), b.global_col(j));
    for (std::size_t i = 0; i < c.local_rows(); ++i)
        for (std::size_t j = 0; j < c.local_cols(); ++j)
            c.local(i,j) = initial(c.global_row(i), c.global_col(j));

    RI::BlockCyclic::detail::gemm_gpu(a, b, c, workspace, beta);
    double error = 0.0;
    for (std::size_t i = 0; i < c.local_rows(); ++i)
        for (std::size_t j = 0; j < c.local_cols(); ++j) {
            const auto row = c.global_row(i), col = c.global_col(j);
            double expected = beta * initial(row, col);
            for (int p = 0; p < k; ++p) expected += left(row,p) * right(p,col);
            const double value = c.local(i,j);
            if (!std::isfinite(value)) throw std::runtime_error("Nonfinite GPU SUMMA result");
            error = std::max(error, std::abs(expected - value));
        }
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, layout.comm());
    return error;
}

void check_gpu_summa() {
    RI::Pair2D_Grid grid(MPI_COMM_WORLD, {11});
    RI::BlockCyclic::Layout layout(grid, 3);
    RI::GPU_Backend::Context context(grid.comm());
    RI::BlockCyclic::detail::GPUSummaWorkspace workspace(context.queue());

    double error = check_product(layout, workspace, 7, 5, 8, 0.25);
    auto& panels = workspace.host_panels();
    const auto* left = panels.left.data();
    const auto* right = panels.right.data();
    error = std::max(error, check_product(layout, workspace, 2, 4, 2, 0.0));
    if (panels.left.data() != left || panels.right.data() != right)
        throw std::runtime_error("GPU SUMMA reallocated host panels for a smaller product");
    error = std::max(error, check_product(layout, workspace, 2, 4, 0, -0.25));
    error = std::max(error, check_product(layout, workspace, 11, 7, 8, -0.25));
    error = std::max(error, check_product(layout, workspace, 7, 5, 7, 0.0));
    if (error > 1e-11) throw std::runtime_error("GPU SUMMA differs from the scalar reference");
    if (grid.rank() == 0)
        std::cout << "gpu_summa_workspace ranks=" << grid.size()
                  << " max_abs_error=" << error << " PASS\n";
}

} // namespace
#endif

int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    int rank, tasks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&tasks);
    if (argc == 2 && std::string(argv[1]) == "--gpu-summa") {
#if defined(__GPU_RI) && defined(__DDLA_RI)
        try {
            check_gpu_summa();
        } catch (const std::exception& error) {
            std::cerr << "rank " << rank << " -- " << error.what() << '\n';
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        MPI_Finalize();
        return 0;
#else
        if (rank == 0) std::cerr << "--gpu-summa requires a LibDDLA GPU build\n";
        MPI_Finalize();
        return 1;
#endif
    }
    int ok = 1;
    {
        RI::Pair2D_Grid grid(MPI_COMM_WORLD,{11});
        RI::BlockCyclic::Layout layout(grid,3);
        constexpr int rows = 13, cols = 17;
        RI::BlockCyclic::Matrix matrix(layout,rows,cols);
        std::vector<int> ownership(rows*cols);
        for (std::size_t i = 0; i < matrix.local_rows(); ++i)
            for (std::size_t j = 0; j < matrix.local_cols(); ++j) {
                const auto r = matrix.global_row(i), c = matrix.global_col(j);
                if (r >= rows || c >= cols || layout.owner(r,c) != rank ||
                    matrix.local_row(r) != i || matrix.local_col(c) != j) {
                    ok = 0;
                    continue;
                }
                ++ownership[r*cols+c];
            }
        MPI_Allreduce(MPI_IN_PLACE,ownership.data(),rows*cols,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        for (int count : ownership) if (count != 1) ok = 0;
        // Both rows are wider than a transfer wave, and the source is transposed
        // in memory. Receivers must use both the transmitted offset and strides.
        constexpr std::size_t width = 530019, height = 2;
        std::vector<double> source(width*height);
        const auto value = [&](std::size_t i, std::size_t j) { return double(i*width+j); };
        for (std::size_t j = 0; j < width; ++j) for (std::size_t i = 0; i < height; ++i)
            source[j*height+i] = value(rank*height+i,j);
        std::vector<unsigned char> seen(rank == 0 ? tasks*width*height : 0);
        bool sent = false;
        RI::BlockCyclic::transfer_rectangles(layout,[&](RI::BlockCyclic::Rect& part) {
            if (sent) return false;
            part = {0,rank*height,0,height,width,source.data(),1,height};
            sent = true;
            return true;
        },[&](const RI::BlockCyclic::Rect& part) {
            if (rank != 0 || part.dest != 0 || part.row+part.rows > tasks*height ||
                part.col+part.cols > width) { ok = 0; return; }
            for (std::size_t i = 0; i < part.rows; ++i) for (std::size_t j = 0; j < part.cols; ++j) {
                const auto row = part.row+i, col = part.col+j;
                if (part.data[i*part.row_stride+j*part.col_stride] != value(row,col)) ok = 0;
                auto& slot = seen[row*width+col];
                if (slot) ok = 0;
                slot = 1;
            }
        });
        for (auto hits : seen) if (hits != 1) ok = 0;
        MPI_Allreduce(MPI_IN_PLACE,&ok,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    }
    if (rank == 0) std::cout << "matrix_ownership_and_skewed_transfer ranks=" << tasks
                             << " rectangle=2x530019 " << (ok?"PASS":"FAIL") << '\n';
    MPI_Finalize();
    return ok ? 0 : 1;
}
