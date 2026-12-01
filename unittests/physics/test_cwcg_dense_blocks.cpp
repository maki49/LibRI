// Run under MPI with 1, 4 and 6 ranks (including a rectangular process grid).
#include <RI/physics/GW_Loop3_2D.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Solver = RI::GW_BlockCyclic;
using Tile = RI::Tensor<double>;
using Pair = std::pair<int, int>;
using Blocks = std::map<Pair, Tile>;
const std::array<int, 4> atoms{2, 5, 9, 17};
const Solver::Basis ao{{2, 3}, {5, 1}, {9, 2}, {17, 3}};
const Solver::Basis aux{{2, 2}, {5, 3}, {9, 1}, {17, 4}};
constexpr double cutoff = 0.125;

enum class Field { C, W, G };

Tile make_tile(Field field, int i, int j) {
    const int a = atoms.at(i), b = atoms.at(j);
    const RI::Shape_Vector dims = field == Field::C ? RI::Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}
        : field == Field::W ? RI::Shape_Vector{aux.at(a), aux.at(b)} : RI::Shape_Vector{ao.at(a), ao.at(b)};
    Tile tile(dims);
    for (std::size_t k = 0; k < tile.shape.get_shape_all(); ++k) {
        const int s = 19*i + 23*j + 13*static_cast<int>(field) + 17*static_cast<int>(k);
        tile.ptr()[k] = ((s + 7*i*j + 11) % 43 - 21) / 16.0 + 0.13 * std::sin(0.29*s);
    }
    return tile;
}

Blocks sparse_field(Field field) {
    Blocks blocks;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        if (i != j && (i + 2*j + static_cast<int>(field)) % 5 == 0) continue;
        Tile tile = make_tile(field, i, j);
        if (i == j && i < 2) {
            // Exactly on the strict cutoff, or retained only after additive aliases fold.
            const double value = i == 0 ? cutoff : 1.5 * cutoff;
            std::fill_n(tile.ptr(), tile.shape.get_shape_all(), value);
        }
        blocks.emplace(Pair{atoms.at(i), atoms.at(j)}, std::move(tile));
    }
    return blocks;
}

Solver::Native distributed_input(const Blocks& full, int rank, int tasks) {
    Solver::Native result;
    for (const auto& block : full) {
        const auto key = block.first;
        const int owner = (5*key.first + 7*key.second) % tasks;
        for (int part = 0; part < 3; ++part) {
            if ((owner + (part == 2)) % tasks != rank) continue;
            const Solver::Cell translation = part == 1 ? Solver::Cell{1, 0, -2} : Solver::Cell{};
            auto& tile = result[key.first][{key.second, translation}];
            if (tile.empty()) tile = Tile(block.second.shape);
            for (std::size_t k = 0; k < tile.shape.get_shape_all(); ++k)
                tile.ptr()[k] += block.second.ptr()[k] * (part == 0 ? 0.5 : 0.25);
        }
    }
    return result;
}

Blocks screened(Blocks full, double threshold) {
    for (auto it = full.begin(); it != full.end();) {
        const auto& tile = it->second;
        double peak = 0;
        for (std::size_t k = 0; k < tile.shape.get_shape_all(); ++k)
            peak = std::max(peak, std::abs(tile.ptr()[k]));
        if (peak <= threshold) it = full.erase(it);
        else ++it;
    }
    return full;
}

double get(const Blocks& blocks, int a, std::size_t row, int b, std::size_t col) {
    const auto it = blocks.find({a,b});
    return it == blocks.end() ? 0 : it->second(row,col);
}

// Literal orbital sums on the screened atom tensors, independent of matrix packing,
// process-grid indexing, factorization, and coefficient symmetries.
Blocks reference(const Blocks& c, const Blocks& w, const Blocks& g) {
    Blocks sigma;
    for (int a : atoms) for (int b : atoms)
        sigma[{a,b}] = Tile({ao.at(a), ao.at(b)});
    for (const auto& left : c) for (const auto& right : c) {
        const int a = left.first.first, i = left.first.second;
        const int b = right.first.first, j = right.first.second;
        for (std::size_t u = 0; u < aux.at(a); ++u) for (std::size_t v = 0; v < aux.at(b); ++v)
        for (std::size_t p = 0; p < ao.at(a); ++p) for (std::size_t x = 0; x < ao.at(i); ++x)
        for (std::size_t q = 0; q < ao.at(b); ++q) for (std::size_t y = 0; y < ao.at(j); ++y) {
            const double cw = left.second(u,p,x) * get(w,a,u,b,v) * right.second(v,q,y);
            sigma.at({i,j})(x,y) += cw * get(g,a,p,b,q);
            sigma.at({i,b})(x,q) += cw * get(g,a,p,j,y);
            sigma.at({a,j})(p,y) += cw * get(g,i,x,b,q);
            sigma.at({a,b})(p,q) += cw * get(g,i,x,j,y);
        }
    }
    return sigma;
}

void verify(const Solver::Native& actual, const Blocks& expected, MPI_Comm comm, const std::string& label) {
    std::array<int, 16> supplied{};
    int rank, tasks, dimensions[2]{};
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&tasks);
    MPI_Dims_create(tasks,2,dimensions);
    int valid = 1;
    double error = 0, scale = 0;
    for (const auto& row : actual) for (const auto& entry : row.second) {
        auto expected_tile = expected.find({row.first, entry.first.first});
        if (expected_tile == expected.end() || entry.first.second != Solver::Cell{}) { valid = 0; continue; }
        const auto i = std::find(atoms.begin(),atoms.end(),row.first) - atoms.begin();
        const auto j = std::find(atoms.begin(),atoms.end(),entry.first.first) - atoms.begin();
        if ((i % dimensions[0]) * dimensions[1] + j % dimensions[1] != rank) valid = 0;
        ++supplied[4*i + j];
        const auto& tile = entry.second;
        const auto& target = expected_tile->second;
        if (tile.shape.size() != 2 || tile.shape[0] != target.shape[0] || tile.shape[1] != target.shape[1]) {
            valid = 0;
            continue;
        }
        for (std::size_t k = 0; k < tile.shape.get_shape_all(); ++k) {
            if (!std::isfinite(tile.ptr()[k])) valid = 0;
            error = std::max(error, std::abs(tile.ptr()[k] - target.ptr()[k]));
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, supplied.data(), supplied.size(), MPI_INT, MPI_SUM, comm);
    for (std::size_t i = 0; i < atoms.size(); ++i) for (std::size_t j = 0; j < atoms.size(); ++j) {
        const auto& target = expected.at({atoms[i],atoms[j]});
        double peak = 0;
        for (std::size_t k = 0; k < target.shape.get_shape_all(); ++k)
            peak = std::max(peak, std::abs(target.ptr()[k]));
        if (supplied[4*i+j] > 1 || (peak > 0 && supplied[4*i+j] == 0)) valid = 0;
        scale = std::max(scale, peak);
    }
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm);
    if (!valid || scale == 0 || error > 1e-11 * std::max(1.0,scale))
        throw std::runtime_error(label+" failed with max_abs_error="+std::to_string(error));
    if (rank == 0) std::cout << label << " max_abs_error=" << error << '\n';
}

void set_parallel(Solver& gw, MPI_Comm comm, const Solver::Cell& period) {
    std::map<int, Solver::Position> positions;
    for (int a : atoms) positions[a] = {double(a),0,0};
    const std::array<Solver::Position,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
    gw.set_parallel(comm,positions,lattice,period);
}

template<class Call>
void expect_invalid(MPI_Comm comm, const char* label, Call&& call) {
    int rejected = 0;
    try { call(); } catch (const std::invalid_argument&) { rejected = 1; }
    MPI_Allreduce(MPI_IN_PLACE,&rejected,1,MPI_INT,MPI_MIN,comm);
    if (!rejected) throw std::runtime_error(std::string(label)+" was not rejected collectively");
}

// Dense mixed species can concentrate the heavy pairs on a single physical owner.
void check_reordering(MPI_Comm comm) {
    using RI::Pair2D::detail::basis_atom_order;
    const RI::Pair2D_Grid::Atoms ids{2,5,9,17,25,30,42,55};
    Solver::Basis n,m;
    std::map<int,Solver::Position> positions;
    for (std::size_t i=0; i<ids.size(); ++i) {
        n[ids[i]]=13;
        m[ids[i]]= i%2 ? 13 : 61;
        positions[ids[i]]={double(i),0,0};
    }
    const auto order = basis_atom_order(ids,2,2,n,m);
    for (int parity=0; parity<2; ++parity) {
        int heavy=0;
        for (std::size_t i=parity; i<order.size(); i+=2) heavy += m.at(order[i])==61;
        if (heavy!=2) throw std::runtime_error("Uneven mixed-basis assignment");
    }
    const RI::Pair2D_Grid::Atoms two{2,5};
    if (basis_atom_order(two,2,2,n,m)!=two || basis_atom_order(ids,2,2,n,n)!=ids)
        throw std::runtime_error("Reordered a uniform or two-atom basis");
    int size;
    MPI_Comm_size(comm,&size);
    const std::array<Solver::Position,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
    for (bool enabled : {true,false}) {
        Solver solver;
        solver.use_dense_blocks(n,m,3);
        solver.use_basis_reordering(enabled);
        solver.set_parallel(comm,positions,lattice,{1,1,1});
        if ((!enabled || size==1) && solver.uses_reordered_atoms())
            throw std::runtime_error("Unexpected reordering");
        if (enabled && (size==4 || size==6) && !solver.uses_reordered_atoms())
            throw std::runtime_error("Mixed basis did not select reordering");
    }
}

void selection(MPI_Comm comm) {
    int rank, tasks;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&tasks);
    for (int edge : {-1,0}) {
        Solver bad;
        bad.use_dense_blocks(ao,aux,edge);
        expect_invalid(comm,"Invalid block size",[&] { set_parallel(bad,comm,{1,1,1}); });
    }
    if (tasks > 1) {
        Solver conflicting;
        conflicting.use_basis_reordering(rank==0);
        conflicting.use_atom_pairs(ao,aux);
        expect_invalid(comm,"Conflicting reorder settings",[&] { set_parallel(conflicting,comm,{1,1,1}); });
        Solver bad;
        bad.use_dense_blocks(ao,aux,rank == 0 ? 1 : 3);
        expect_invalid(comm,"Inconsistent block sizes",[&] { set_parallel(bad,comm,{1,1,1}); });
    }
    Solver unsupported;
    unsupported.use_dense_blocks(ao,aux,3);
    expect_invalid(comm,"Unsupported period",[&] { set_parallel(unsupported,comm,{2,1,1}); });
    Solver pairs;
    pairs.use_dense_blocks(ao,aux,3);
    pairs.use_atom_pairs(ao,aux);
    set_parallel(pairs,comm,{1,1,1});
    if (pairs.uses_dense_blocks() || !pairs.uses_atom_pairs())
        throw std::runtime_error("Switching back to atom pairs failed");
    const auto c = sparse_field(Field::C), w = sparse_field(Field::W), g = sparse_field(Field::G);
    pairs.set_Cs(distributed_input(c,rank,tasks),cutoff);
    pairs.set_Ws(distributed_input(w,rank,tasks),cutoff);
    pairs.set_Gs(distributed_input(g,rank,tasks),cutoff);
    pairs.cal_Sigmas();
    verify(pairs.Sigmas,reference(screened(c,cutoff),screened(w,cutoff),screened(g,cutoff)),comm,"atom_pair_control");
}

void run(MPI_Comm comm, int block_size, bool gpu, bool atom_pairs) {
    int rank, tasks;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&tasks);
    Solver gw;
    gw.use_gpu(gpu);
    if (atom_pairs) gw.use_atom_pairs(ao,aux);
    else gw.use_dense_blocks(ao,aux,block_size);
    set_parallel(gw,comm,{1,1,1});
    if (tasks==4 && !gw.uses_reordered_atoms())
        throw std::runtime_error("Numerical fixture did not exercise reordered ownership");
    gw.set_symmetry(false,{});
    if (gw.uses_dense_blocks() == atom_pairs)
        throw std::runtime_error("Requested CWCG backend was not selected");
    const std::string description = " ranks="+std::to_string(tasks)+" block="+std::to_string(block_size);
    auto set = [&](const Blocks& blocks) { return distributed_input(blocks,rank,tasks); };

    const auto c = sparse_field(Field::C), w = sparse_field(Field::W), g = sparse_field(Field::G);
    const std::array<std::string,3> names{"mixed-C","mixed-W","mixed-G"};
    gw.set_Cs(set(c),cutoff,names[0]);
    gw.set_Ws(set(w),cutoff,names[1]);
    gw.set_Gs(set(g),cutoff,names[2]);
    gw.cal_Sigmas(names);
    verify(gw.Sigmas,reference(screened(c,cutoff),screened(w,cutoff),screened(g,cutoff)),
           comm,"combined"+description);

    const Blocks cl{{{atoms[0],atoms[1]},make_tile(Field::C,0,1)},
                    {{atoms[2],atoms[3]},make_tile(Field::C,2,3)}};
    const Blocks wl{{{atoms[0],atoms[2]},make_tile(Field::W,0,2)}};
    gw.set_Cs(set(cl),0);
    gw.set_Ws(set(wl),0);
    Solver::Native invalid;
    if (rank == 0) invalid[atoms[0]][{atoms[2],Solver::Cell{}}] = Tile({1,1});
    expect_invalid(comm,"Malformed G",[&] { gw.set_Gs(invalid,0); });
    for (int i : {0,1}) for (int j : {2,3}) {
        const Blocks gl{{{atoms[i],atoms[j]},make_tile(Field::G,i,j)}};
        gw.set_Gs(set(gl),0);
        gw.cal_Sigmas();
        verify(gw.Sigmas,reference(cl,wl,gl),comm,"label_"+std::to_string(10*(1+i)+j-1)+description);
        gw.free_Gs();
    }
    gw.set_Gs({},0);
    gw.cal_Sigmas();
    int empty = gw.Sigmas.empty();
    MPI_Allreduce(MPI_IN_PLACE,&empty,1,MPI_INT,MPI_MIN,comm);
    if (!empty) throw std::runtime_error("Empty G must give an empty output map");
    // Named data must survive calls and frees involving the default suffix.
    gw.cal_Sigmas(names);
    verify(gw.Sigmas,reference(screened(c,cutoff),screened(w,cutoff),screened(g,cutoff)),
           comm,"named_reuse"+description);
    if (gpu) {
        if (rank == 0) gw.free_Cs(names[0]);
        expect_invalid(comm,"Freed C suffix",[&] { gw.cal_Sigmas(names); });
        auto replacement = c;
        for (auto& item : replacement) {
            item.second = item.second.copy();
            *item.second.data *= 1.25;
        }
        gw.set_Cs(set(replacement),cutoff,names[0]);
        gw.cal_Sigmas(names);
        verify(gw.Sigmas,reference(screened(replacement,cutoff),screened(w,cutoff),screened(g,cutoff)),
               comm,"coefficients_reloaded"+description);
    }
    if (rank == 0) gw.free_Ws(names[1]);
    expect_invalid(comm,"Missing W suffix on one rank",[&] { gw.cal_Sigmas(names); });
}

} // namespace

int main(int argc, char** argv) {
    int provided, rank, tasks;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&tasks);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD,0,tasks-1-rank,&comm);
    try {
        if (provided < MPI_THREAD_FUNNELED) throw std::runtime_error("MPI_THREAD_FUNNELED required");
        check_reordering(comm);
        selection(comm);
        const std::string mode = argc == 2 ? argv[1] : "";
        if (argc > 2 || (argc == 2 && mode != "--gpu-pair" && mode != "--gpu-block"))
            throw std::invalid_argument("Expected no arguments, --gpu-pair or --gpu-block");
        if (mode == "--gpu-pair") run(comm, 0, true, true);
        else for (int block : {1,3,64}) run(comm, block, mode == "--gpu-block", false);
    } catch (const std::exception& error) {
        std::cerr << "rank " << rank << " -- " << error.what() << std::endl;
        MPI_Abort(comm,1);
    }
    MPI_Comm_free(&comm);
    MPI_Finalize();
}
