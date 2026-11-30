#pragma once
#include "RPA.h"
#include "AtomPair_Inputs.h"
#include "Pair2D_Chi0.h"

namespace RI {
class RPA_AtomPair : public Pair2D::AtomPairInputs<RPA<int,int,3,double>> {
    using Original = RPA<int,int,3,double>;
public:
    void set_Gs_pos(const Native &m, double threshold, const std::string &suffix = "") {
        if (!grid_) return Original::set_Gs_pos(m, threshold, suffix);
        store("Gs_pos_", suffix, m, threshold, 2);
        flag_finish.Gs_pos = true;
    }
    void set_Gs_neg(const Native &m, double threshold, const std::string &suffix = "") {
        if (!grid_) return Original::set_Gs_neg(m, threshold, suffix);
        store("Gs_neg_", suffix, m, threshold, 2);
        flag_finish.Gs_neg = true;
    }
    void free_Gs_pos(const std::string &suffix = "") {
        if (!grid_) return Original::free_Gs_pos(suffix);
        inputs_.erase("Gs_pos_" + suffix);
        flag_finish.Gs_pos = false;
    }
    void free_Gs_neg(const std::string &suffix = "") {
        if (!grid_) return Original::free_Gs_neg(suffix);
        inputs_.erase("Gs_neg_" + suffix);
        flag_finish.Gs_neg = false;
    }
    void cal_chi0s(const std::array<std::string,3> &suffix = {"","",""}) {
        if (!grid_) return Original::cal_chi0s(suffix);
        Tiles out;
        Pair2D::chi0(*grid_, ao_, aux_, inputs_.at("Cs_" + suffix[0]),
                     inputs_.at("Gs_pos_" + suffix[1]), inputs_.at("Gs_neg_" + suffix[2]), out);
        chi0s = native_output(std::move(out));
    }
};
} // namespace RI
