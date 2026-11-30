// Six ranks exercise the bounded pairwise path when every sender targets rank 0.
#include <RI/physics/BlockCyclic_Matrix.h>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    int rank, tasks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&tasks);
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
