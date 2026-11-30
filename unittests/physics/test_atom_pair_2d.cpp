// Run the same executable under mpirun -np 1, 4, and 6. The last layout is rectangular.
#include <RI/physics/GW_AtomPair.h>
#include <RI/physics/RPA_AtomPair.h>
#include <RI/physics/RPA_Loop3_2D.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
using Basis = std::map<int,std::size_t>;
using Cell = std::array<int,3>;
using Native = RI::GW_AtomPair::Native;
using Tile = RI::Tensor<double>;
using Key = std::pair<int,int>;
using Blocks = std::map<Key,Tile>;

const std::vector<int> atoms{2,5,9,17};
const Basis ao{{2,3},{5,1},{9,2},{17,2}}, aux{{2,2},{5,3},{9,1},{17,4}};
constexpr double threshold = 0.125;

double largest(const Tile& t) {
    double result = 0;
    for (std::size_t x = 0; x < t.shape.get_shape_all(); ++x) result = std::max(result,std::abs(t.ptr()[x]));
    return result;
}

// The independent, tiny reference field is complete on each process. Actual public setter
// inputs have disjoint file owners, plus physically additive cross-rank and periodic aliases.
struct Fixture {
    Native local;
    Blocks screened;
    Fixture(int role, int rank, int tasks) {
        for (std::size_t i = 0; i < atoms.size(); ++i) for (std::size_t j = 0; j < atoms.size(); ++j) {
            if ((i + 3*j + role) % 7 == 0 && i != j) continue;
            const int a = atoms[i], b = atoms[j];
            const RI::Shape_Vector dims = role == 0 ? RI::Shape_Vector{aux.at(a),ao.at(a),ao.at(b)}
                : role == 1 ? RI::Shape_Vector{aux.at(a),aux.at(b)} : RI::Shape_Vector{ao.at(a),ao.at(b)};
            Tile raw(dims);
            for (std::size_t x = 0; x < raw.shape.get_shape_all(); ++x) {
                double f = std::sin((1.77 * role + 0.58 * i + 0.91 * j + 0.13 * x + 0.31)
                                    * (1.0 + 0.07 * role + 0.11 * x));
                if (i == 0 && j == 0) f = threshold;       // Exactly at cutoff after all aliases fold.
                if (i == 1 && j == 1) f = 1.5 * threshold; // All three pieces are individually below cutoff.
                raw.ptr()[x] = f;
            }
            if (largest(raw) > threshold) screened.emplace(Key{a,b},raw);
            const int source = static_cast<int>((5*i + 7*j + role) % tasks);
            const std::array<int,3> source_ranks{source,source,(source+1)%tasks};
            const std::array<Cell,3> translations{{Cell{}, Cell{1,-2,0}, Cell{0,0,3}}};
            const double fractions[3]{0.5,0.25,0.25};
            for (std::size_t k = 0; k < 3; ++k) if (rank == source_ranks[k]) {
                Tile part(dims);
                for (std::size_t x=0; x<raw.shape.get_shape_all(); ++x) part.ptr()[x] = fractions[k] * raw.ptr()[x];
                local[a].emplace(std::make_pair(b,translations[k]),std::move(part));
            }
        }
    }
};

double at2(const Blocks& blocks, int a, int b, std::size_t p, std::size_t q) {
    auto pos=blocks.find({a,b});
    return pos == blocks.end() ? 0.0 : pos->second(p,q);
}

// Independent literal sum over two ordered coefficient blocks and all six orbital indices.
// GW sums the four choices of which AO on each coefficient contracts G. Chi0 sums both
// direct and crossed G products for each sign assignment. No symmetry of G or C is used.
void reference(const Blocks& c, const Blocks& w, const Blocks& g, const Blocks& gn,
               Blocks& sigma, Blocks& chi) {
    for (int a : atoms) for (int b : atoms) {
        sigma[{a,b}] = Tile({ao.at(a),ao.at(b)});
        chi[{a,b}] = Tile({aux.at(a),aux.at(b)});
    }
    for (const auto& left : c) for (const auto& right : c) {
        const int a=left.first.first, i=left.first.second, b=right.first.first, j=right.first.second;
        for (std::size_t u=0; u<aux.at(a); ++u) for (std::size_t v=0; v<aux.at(b); ++v)
        for (std::size_t p=0; p<ao.at(a); ++p) for (std::size_t ii=0; ii<ao.at(i); ++ii)
        for (std::size_t s=0; s<ao.at(b); ++s) for (std::size_t jj=0; jj<ao.at(j); ++jj) {
            double factor = left.second(u,p,ii) * right.second(v,s,jj);
            double cw = factor * at2(w,a,b,u,v);
            double gab=at2(g,a,b,p,s), gaj=at2(g,a,j,p,jj), gib=at2(g,i,b,ii,s), gij=at2(g,i,j,ii,jj);
            sigma.at({i,j})(ii,jj) += cw * gab;
            sigma.at({i,b})(ii,s) += cw * gaj;
            sigma.at({a,j})(p,jj) += cw * gib;
            sigma.at({a,b})(p,s) += cw * gij;
            chi.at({a,b})(u,v) += factor * (gab*at2(gn,i,j,ii,jj) + gaj*at2(gn,i,b,ii,s)
                                            + gij*at2(gn,a,b,p,s) + gib*at2(gn,a,j,p,jj));
        }
    }
}

void compare(const char* name, const Native& actual, const Blocks& expected, int rank, int tasks) {
    int dims[2]{};
    MPI_Dims_create(tasks,2,dims);
    const std::size_t n = atoms.size();
    std::vector<int> present(n*n,0);
    int valid = 1;
    double local_error = 0, peak = 0;
    for (const auto& row : actual) for (const auto& entry : row.second) {
        auto x=std::find(atoms.begin(),atoms.end(),row.first), y=std::find(atoms.begin(),atoms.end(),entry.first.first);
        if (x == atoms.end() || y == atoms.end() || entry.first.second != Cell{}) { valid=0; continue; }
        const int i=static_cast<int>(x-atoms.begin()), j=static_cast<int>(y-atoms.begin());
        ++present[i*n+j];
        if ((i % dims[0]) * dims[1] + (j % dims[1]) != rank) valid=0;
        const auto& target = expected.at({row.first,entry.first.first});
        const auto& block = entry.second;
        if (block.shape.size()!=2 || block.shape[0]!=target.shape[0] || block.shape[1]!=target.shape[1]) {
            valid=0; continue;
        }
        for (std::size_t k=0; k<target.shape.get_shape_all(); ++k) {
            if (!std::isfinite(block.ptr()[k])) valid=0;
            local_error = std::max(local_error,std::abs(block.ptr()[k]-target.ptr()[k]));
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,present.data(),static_cast<int>(present.size()),MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    int nblocks=0;
    for (std::size_t i=0; i<n; ++i) for (std::size_t j=0; j<n; ++j) {
        double v = largest(expected.at({atoms[i],atoms[j]}));
        peak=std::max(peak,v);
        int copies = present[i*n+j];
        if (copies > 1 || (v > 1e-14 && copies != 1)) valid=0;
        nblocks += copies;
    }
    MPI_Allreduce(MPI_IN_PLACE,&local_error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,&valid,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!valid || !peak || local_error > 1e-11*std::max(1.0,peak)) throw std::runtime_error(std::string(name)+" incorrect");
    if (rank == 0) std::cout << name << " ranks=" << tasks << " grid=" << dims[0] << 'x' << dims[1]
                              << " unique_blocks=" << nblocks << " max_abs_ref=" << peak
                              << " max_abs_error=" << std::setprecision(12) << local_error << '\n';
}

template<class Solver>
void setup(Solver& solver) {
    std::map<int,std::array<double,3>> positions;
    for (int atom : atoms) positions[atom] = {0,0,0};
    const std::array<std::array<double,3>,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
    solver.use_atom_pairs(ao,aux);
    solver.set_parallel(MPI_COMM_WORLD,positions,lattice,{1,1,1});
    solver.set_symmetry(false,{});
    if (!solver.uses_atom_pairs()) throw std::logic_error("Atom pair path was not selected");
}

// W selects a single ordered pair of coefficient centers. With four distinct end
// atoms, the four possible G keys select four different LibRI GW labels individually.
void isolate_gw_labels(int rank, int tasks) {
    const int a=atoms[0], i=atoms[1], b=atoms[2], j=atoms[3];
    Blocks c, w;
    const auto values=[](const RI::Shape_Vector& shape,int seed) {
        Tile result(shape);
        for (std::size_t k=0; k<shape.get_shape_all(); ++k) result.ptr()[k] = std::sin(0.47*(k+seed));
        return result;
    };
    c[{a,i}] = values({aux.at(a),ao.at(a),ao.at(i)},1);
    c[{b,j}] = values({aux.at(b),ao.at(b),ao.at(j)},2);
    w[{a,b}] = values({aux.at(a),aux.at(b)},3);
    const auto local=[&](const Blocks& input) {
        Native result;
        for (const auto& e:input) if ((e.first.first+3*e.first.second)%tasks == rank)
            result[e.first.first].emplace(std::make_pair(e.first.second,Cell{}),e.second);
        return result;
    };
    RI::GW_AtomPair gw;
    setup(gw);
    gw.set_Cs(local(c),0);
    gw.set_Ws(local(w),0);
    // A malformed tensor on just one process must fail everywhere before the next collective.
    Native bad;
    if (rank==0) bad[a][{b,Cell{}}]=Tile({1,1});
    int caught=0;
    try { gw.set_Gs(bad,0); } catch(const std::invalid_argument&) { caught=1; }
    MPI_Allreduce(MPI_IN_PLACE,&caught,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!caught) throw std::logic_error("Malformed rank-local shape was not rejected collectively");
    const Key keys[4]{{a,b},{a,j},{i,b},{i,j}};
    const char* labels[4]{"Sigma_11","Sigma_12","Sigma_21","Sigma_22"};
    for (int f=0; f<4; ++f) {
        const auto key=keys[f];
        Blocks g, sigma, chi;
        g[key]=values({ao.at(key.first),ao.at(key.second)},4+f);
        reference(c,w,g,{},sigma,chi);
        gw.set_Gs(local(g),0);
        gw.cal_Sigmas();
        compare(labels[f],gw.Sigmas,sigma,rank,tasks);
        gw.free_Gs();
    }
    gw.set_Gs({},0);
    gw.cal_Sigmas();
    int empty = gw.Sigmas.empty();
    MPI_Allreduce(MPI_IN_PLACE,&empty,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!empty) throw std::logic_error("Empty G must give an empty Sigma on every rank");
}

// Check the packed host panels. Missing sparse blocks have an
// empty offset range. The two reordered layouts feed different CWCG products.
void check_packed_panels(const Fixture& coeff, const std::vector<int>& ids) {
    using Grid = RI::Pair2D_Grid;
    using Scope = Grid::Scope;
    Grid grid(MPI_COMM_WORLD,ids);
    Blocks local;
    for (int i : ids) for (int j : ids) {
        auto e = coeff.screened.find({i,j});
        if (e != coeff.screened.end() && grid.owner(i,j)==grid.rank()) local.insert(*e);
    }
    Grid::PackedPanel packed;
    for (int k : ids)
        for (Scope scope : {Scope::Row, Scope::Column, Scope::RowShared, Scope::ColumnShared}) {
            const bool row = scope==Scope::Row || scope==Scope::RowShared;
            const bool k_first = scope==Scope::Column || scope==Scope::RowShared;
            const auto& axis = row ? grid.row_atoms() : grid.col_atoms();
            for (int order=0; order<3; ++order) {
                grid.atom_panel(local,k,scope,packed,order==1,order==2);
                if (packed.offsets.size()!=axis.size()+1 || packed.offsets.front()!=0)
                    throw std::runtime_error("Packed atom panel offset count");
                std::size_t offset=0;
                for (std::size_t a=0; a<axis.size(); ++a) {
                    const Key key = k_first ? Key{k,axis[a]} : Key{axis[a],k};
                    const auto entry=coeff.screened.find(key);
                    if (entry!=coeff.screened.end()) {
                        const auto& t=entry->second;
                        const auto u=t.shape[0], p=t.shape[1], q=t.shape[2];
                        for (std::size_t i=0; i<u; ++i) for (std::size_t j=0; j<p; ++j)
                            for (std::size_t l=0; l<q; ++l) {
                                std::size_t index=(i*p+j)*q+l;
                                if (order==1) index=(j*u+i)*q+l;
                                if (order==2) index=(j*q+l)*u+i;
                                if (packed.values.at(offset+index)!=t(i,j,l))
                                    throw std::runtime_error("Packed atom panel coefficient order");
                            }
                        offset+=u*p*q;
                    }
                    if (packed.offsets[a+1]!=offset)
                        throw std::runtime_error("Packed atom panel offset");
                }
                if (packed.values.size()!=offset)
                    throw std::runtime_error("Packed atom panel size");
            }
        }
}

void run(int rank, int tasks, bool gpu) {
    isolate_gw_labels(rank,tasks);
    const Fixture c(0,rank,tasks), w(1,rank,tasks), gp(2,rank,tasks), gn(3,rank,tasks);
    Blocks sigma, chi;
    check_packed_panels(c,atoms);
    check_packed_panels(c,{atoms.back()}); // empty local atom axes on larger grids
    reference(c.screened,w.screened,gp.screened,gn.screened,sigma,chi);
    {
        RI::GW_AtomPair gw;
        setup(gw);
        gw.set_Cs(c.local,threshold,"orbitals");
        gw.set_Ws(w.local,threshold,"screened");
        gw.set_Gs(gp.local,threshold,"positive");
        gw.cal_Sigmas({"orbitals","screened","positive"});
        compare("Sigma",gw.Sigmas,sigma,rank,tasks);
        gw.free_Gs("positive"); gw.free_Ws("screened"); gw.free_Cs("orbitals");
    }
    auto check_chi0 = [&](auto& rpa, const char* label, bool check_missing) {
        setup(rpa);
        rpa.set_Cs(c.local,threshold,"orbitals");
        rpa.set_Gs_pos(gp.local,threshold,"positive");
        rpa.set_Gs_neg(gn.local,threshold,"negative");
        rpa.cal_chi0s({"orbitals","positive","negative"});
        compare(label,rpa.chi0s,chi,rank,tasks);
        if (gpu && check_missing) {
            auto copy = rpa;
            if (rank == 0) copy.free_Cs("orbitals");
            auto replacement = c.local;
            for (auto& row : replacement)
                for (auto& entry : row.second) {
                    entry.second = entry.second.copy();
                    *entry.second.data *= 2.0;
                }
            copy.set_Cs(replacement, 2 * threshold, "orbitals");
            copy.cal_chi0s({"orbitals","positive","negative"});
            auto expected = chi;
            for (auto& entry : expected) {
                entry.second = entry.second.copy();
                *entry.second.data *= 4.0;
            }
            const std::string reload_label = std::string(label) + "_coefficients_reloaded";
            compare(reload_label.c_str(),copy.chi0s,expected,rank,tasks);
            rpa.cal_chi0s({"orbitals","positive","negative"});
            const std::string original_label = std::string(label) + "_original_coefficients";
            compare(original_label.c_str(),rpa.chi0s,chi,rank,tasks);
        }
        rpa.set_Gs_neg({},0,"negative");
        rpa.cal_chi0s({"orbitals","positive","negative"});
        int empty = rpa.chi0s.empty();
        MPI_Allreduce(MPI_IN_PLACE,&empty,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        if (!empty) throw std::logic_error("Empty negative-time G must give an empty chi0 on every rank");
        if (check_missing) {
            if (rank == 0) rpa.free_Gs_neg("negative");
            int rejected = 0;
            try {
                rpa.cal_chi0s({"orbitals","positive","negative"});
            } catch (const std::invalid_argument&) {
                rejected = 1;
            }
            MPI_Allreduce(MPI_IN_PLACE, &rejected, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if (!rejected) throw std::logic_error("Missing negative-time G must fail collectively");
        }
        if (!check_missing || rank != 0) rpa.free_Gs_neg("negative");
        rpa.free_Gs_pos("positive"); rpa.free_Cs("orbitals");
    };
    RI::RPA_AtomPair rpa;
    check_chi0(rpa, "chi0_atom_pair", false);
    for (int edge : {0, 3}) {
        RI::RPA_Loop3_2D solver;
        solver.select_layout(edge);
        solver.use_gpu(gpu);
        check_chi0(solver, edge == 0 ? "chi0_loop3_pair" : "chi0_loop3_block", true);
    }
}

} // namespace

int main(int argc, char** argv) {
    int rank=0,tasks=0,provided=0;
    const int requested=MPI_THREAD_FUNNELED;
    MPI_Init_thread(&argc,&argv,requested,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&tasks);
    try {
        if (provided < requested) throw std::runtime_error("Requested MPI thread level unavailable");
        const bool gpu = argc == 2 && std::string(argv[1]) == "--gpu";
        if (argc > 2 || (argc == 2 && !gpu))
            throw std::invalid_argument("Expected no arguments or --gpu");
        run(rank,tasks,gpu);
    } catch (const std::exception& error) {
        std::cerr << "rank " << rank << " -- " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    std::cout.flush();
    MPI_Finalize();
}
