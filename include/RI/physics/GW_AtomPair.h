#pragma once
#include "GW.h"
#include "AtomPair_Inputs.h"
#include "CWCG_AtomOrder.h"
#include "Pair2D_Contraction.h"

namespace RI {
class GW_AtomPair : public Pair2D::AtomPairInputs<GW<int,int,3,double>> {
    using Original = GW<int,int,3,double>;
public:
    // Selected at setup for either real period-one CWCG backend.
    void use_basis_reordering(bool enabled) {
        if (flag_finish.stru) throw std::logic_error("Select the CWCG atom order before set_parallel");
        balance_ = enabled;
    }
    bool uses_reordered_pairs() const { return bool(output_grid_); }

    void set_parallel(const MPI_Comm& comm, const std::map<int,Position>& positions,
                      const std::array<Position,3>& lattice, const Cell& period) {
        output_grid_.reset();
        AtomPairInputs::set_parallel(comm, positions, lattice, period);
        if (!grid_ || grid_->size() == 1) return;
        int enabled = balance_;
        MPI_Allreduce(MPI_IN_PLACE,&enabled,1,MPI_INT,MPI_SUM,grid_->comm());
        if (enabled == 0) return;
        if (enabled != grid_->size())
            throw std::invalid_argument("Inconsistent CWCG atom reordering selection");
        Pair2D::detail::check_basis(*grid_,ao_,aux_);
        Pair2D_Grid::Atoms order;
        int count = 0;
        if (grid_->rank() == 0) {
            order = Pair2D::detail::cwcg_atom_order(grid_->atoms(),grid_->nrows(),grid_->ncols(),ao_,aux_);
            if (order != grid_->atoms()) count = static_cast<int>(order.size());
        }
        MPI_Bcast(&count,1,MPI_INT,0,grid_->comm());
        if (!count) return;
        order.resize(count);
        MPI_Bcast(order.data(),count,MPI_INT,0,grid_->comm());
        auto work = std::make_shared<Pair2D_Grid>(comm,order,Pair2D_Grid::AtomOrder::AsGiven);
        output_grid_ = std::move(grid_);
        grid_ = std::move(work);
    }

    void set_Ws(const Native &m, double threshold, const std::string &suffix = "") {
        if (!grid_) return Original::set_Ws(m, threshold, suffix);
        store("Ws_", suffix, m, threshold, 2);
        flag_finish.Ws = true;
    }
    void set_Gs(const Native &m, double threshold, const std::string &suffix = "") {
        if (!grid_) return Original::set_Gs(m, threshold, suffix);
        store("Gs_", suffix, m, threshold, 2);
        flag_finish.Gs = true;
    }
    void free_Ws(const std::string &suffix = "") {
        if (!grid_) return Original::free_Ws(suffix);
        inputs_.erase("Ws_" + suffix);
        flag_finish.Ws = false;
    }
    void free_Gs(const std::string &suffix = "") {
        if (!grid_) return Original::free_Gs(suffix);
        inputs_.erase("Gs_" + suffix);
        flag_finish.Gs = false;
    }
    void cal_Sigmas(const std::array<std::string,3> &suffix = {"","",""}) {
        if (!grid_) return Original::cal_Sigmas(suffix);
        Tiles out;
        Pair2D::contract(*grid_, ao_, aux_, inputs_.at("Cs_" + suffix[0]),
                         inputs_.at("Ws_" + suffix[1]), inputs_.at("Gs_" + suffix[2]), out);
        Sigmas = gw_output(std::move(out));
    }
protected:
    Native gw_output(Tiles tiles) const {
        if (output_grid_) tiles = output_grid_->to_owners(tiles);
        return native_output(std::move(tiles));
    }

private:
    bool balance_ = true;
    std::shared_ptr<Pair2D_Grid> output_grid_;
};
} // namespace RI
