#pragma once
#include "GW.h"
#include "AtomPair_Inputs.h"
#include "Pair2D_Contraction.h"

namespace RI {
class GW_AtomPair : public Pair2D::AtomPairInputs<GW<int,int,3,double>> {
    using Original = GW<int,int,3,double>;
public:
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
        Sigmas = native_output(std::move(out));
    }
};
} // namespace RI
