#pragma once
#include "RPA_AtomPair.h"
#include "Loop3_2D.h"

namespace RI {
// Real Gamma RPA adapter. Select the basis with use_atom_pairs and call
// select_layout before set_parallel. Other periods use the inherited original.
class RPA_Loop3_2D : public RPA_AtomPair {
    using Base=RPA_AtomPair;
    int edge_=0;
public:
    // Zero selects atom-pair panels. A positive width selects block-cyclic SUMMA.
    void select_layout(int edge) {
        if (flag_finish.stru) throw std::logic_error("Select chi0 layout before set_parallel");
        edge_=edge;
    }
    void cal_chi0s(const std::array<std::string,3>& suffix={"","",""}) {
        if (!grid_) return Base::cal_chi0s(suffix);
        const auto c = inputs_.find("Cs_" + suffix[0]);
        const auto positive = inputs_.find("Gs_pos_" + suffix[1]);
        const auto negative = inputs_.find("Gs_neg_" + suffix[2]);
        int present = c != inputs_.end() && positive != inputs_.end() && negative != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &present, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!present)
            throw std::invalid_argument("Missing C or signed G for Loop3 chi0");
        const Loop3::Dims dims{aux_, ao_, ao_};
        Loop3::Contractions solver(*grid_, dims, dims, edge_);
        chi0s = native_output(solver.chi0(c->second, positive->second, negative->second));
    }
};
}
