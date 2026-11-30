#pragma once

#include "GW_AtomPair.h"
#include "GW_Block2D.h"
#include "Loop3_2D.h"
#include <memory>
#if defined(__GPU_RI) && defined(__DDLA_RI)
#include <optional>
#endif

namespace RI {

// Opt-in real, period-one GW on a scalar-basis block-cyclic process grid.
// Specify the basis before set_parallel. Each rank enters the same setters
// and contractions in the same order, as in GW_AtomPair.
class GW_BlockCyclic : public GW_AtomPair {
public:
    void use_gpu(bool enabled = true) {
        if (flag_finish.stru) throw std::logic_error("Select the GW backend before set_parallel");
        gpu_requested_ = enabled;
    }
    void use_dense_blocks(Basis ao, Basis aux, int block_size = 64) {
        GW_AtomPair::use_atom_pairs(std::move(ao), std::move(aux));
        selected_ = true;
        edge_ = block_size;
    }
    void use_atom_pairs(Basis ao, Basis aux) {
        GW_AtomPair::use_atom_pairs(std::move(ao), std::move(aux));
        selected_ = false;
    }
    void set_parallel(const MPI_Comm &comm, const std::map<int, Position> &positions,
                      const std::array<Position, 3> &lattice, const Cell &period) {
        const bool gamma = period == Cell{1,1,1} && !ao_.empty();
        int mode = selected_ ? edge_ : 0;
        if ((selected_ && mode <= 0) || (!gamma && (selected_ || gpu_requested_))) mode = -1;
        Loop3::detail::validate_options(comm, mode, gpu_requested_);
#if defined(__GPU_RI) && defined(__DDLA_RI)
        block_gpu_.reset();
#endif
        gpu_pair_products_.reset();
        layout_.reset();
        axes_.reset();
        GW_AtomPair::set_parallel(comm, positions, lattice, period);
        if (selected_) {
            axes_ = std::make_unique<Block2D::BasisAxes>(*grid_, ao_, aux_);
            layout_ = std::make_unique<BlockCyclic::Layout>(*grid_, edge_);
#if defined(__GPU_RI) && defined(__DDLA_RI)
            if (gpu_requested_)
                block_gpu_ = std::make_unique<BlockGPU>(grid_->comm());
#endif
        } else if (gpu_requested_) {
            Pair2D::detail::check_basis(*grid_, ao_, aux_);
            auto products = std::make_unique<Loop3::detail::Products>(*grid_);
            products->enable_gpu();
            gpu_pair_products_ = std::move(products);
        }
    }
    bool uses_dense_blocks() const { return bool(layout_); }

    void set_Cs(const Native &in, double threshold, const std::string &suffix = "") {
        if (!uses_dense_blocks()) return GW_AtomPair::set_Cs(in, threshold, suffix);
        set_field("Cs_", 'C', suffix, in, threshold);
        flag_finish.Cs = true;
    }
    void set_Ws(const Native &in, double threshold, const std::string &suffix = "") {
        if (!uses_dense_blocks()) return GW_AtomPair::set_Ws(in, threshold, suffix);
        set_field("Ws_", 'W', suffix, in, threshold);
        flag_finish.Ws = true;
    }
    void set_Gs(const Native &in, double threshold, const std::string &suffix = "") {
        if (!uses_dense_blocks()) return GW_AtomPair::set_Gs(in, threshold, suffix);
        set_field("Gs_", 'G', suffix, in, threshold);
        flag_finish.Gs = true;
    }
    void free_Cs(const std::string &suffix = "") {
        if (!uses_dense_blocks()) {
            GW_AtomPair::free_Cs(suffix);
            if (gpu_pair_products_) gpu_pair_products_->release_atom_pair_workspace();
            return;
        }
        inputs_.erase("Cs_" + suffix);
#if defined(__GPU_RI) && defined(__DDLA_RI)
        if (block_gpu_) block_gpu_->workspace.reset();
#endif
        flag_finish.Cs = false;
    }
    void free_Ws(const std::string &suffix = "") {
        if (!uses_dense_blocks()) return GW_AtomPair::free_Ws(suffix);
        inputs_.erase("Ws_" + suffix);
        flag_finish.Ws = false;
    }
    void free_Gs(const std::string &suffix = "") {
        if (!uses_dense_blocks()) return GW_AtomPair::free_Gs(suffix);
        inputs_.erase("Gs_" + suffix);
        flag_finish.Gs = false;
    }
    void cal_Sigmas(const std::array<std::string,3> &suffix = {"","",""}) {
        if (!layout_ && !gpu_pair_products_) return GW_AtomPair::cal_Sigmas(suffix);
        const auto c = inputs_.find("Cs_" + suffix[0]);
        const auto w = inputs_.find("Ws_" + suffix[1]);
        const auto g = inputs_.find("Gs_" + suffix[2]);
        int available = c != inputs_.end() && w != inputs_.end() && g != inputs_.end();
        MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, grid_->comm());
        if (!available) throw std::invalid_argument("Missing C, W or G for 2D GW");
        Tiles out;
        if (gpu_pair_products_) {
            contract_atom_pairs_gpu(c->second, w->second, g->second, out);
        }
#if defined(__GPU_RI) && defined(__DDLA_RI)
        else if (block_gpu_) {
            auto& workspace = block_gpu_->workspace;
            if (!workspace) workspace.emplace(block_gpu_->context.queue());
            Block2D::detail::contract_owned_gpu(*grid_, ao_, aux_, *axes_, *layout_,
                                               c->second, w->second, g->second, out, *workspace);
        }
#endif
        else {
            Block2D::contract_owned(*grid_, ao_, aux_, *axes_, *layout_, c->second, w->second, g->second, out);
        }
        Sigmas = native_output(std::move(out));
    }

private:
    bool selected_ = false;
    bool gpu_requested_ = false;
    int edge_ = 64;
    std::unique_ptr<Block2D::BasisAxes> axes_;
    std::unique_ptr<BlockCyclic::Layout> layout_;
    std::unique_ptr<Loop3::detail::Products> gpu_pair_products_;
#if defined(__GPU_RI) && defined(__DDLA_RI)
    struct BlockGPU {
        explicit BlockGPU(MPI_Comm comm) : context(comm) {}
        GPU_Backend::Context context;
        std::optional<BlockCyclic::detail::GPUSummaWorkspace> workspace;
    };
    std::unique_ptr<BlockGPU> block_gpu_;
#endif

    void contract_atom_pairs_gpu(const Tiles& c, const Tiles& w, const Tiles& g, Tiles& out) {
        const auto& grid = *grid_;
        Pair2D::detail::check_field(grid, c, ao_, aux_, 'C');
        Pair2D::detail::check_field(grid, w, ao_, aux_, 'W');
        Pair2D::detail::check_field(grid, g, ao_, aux_, 'G');

        const auto compound = Loop3::detail::compound(aux_, ao_);
        const auto weights = Pair2D::local_weights(grid, w);
        auto& products = *gpu_pair_products_;
        auto add = [&out](Tiles contribution) {
            for (auto& item : contribution) {
                auto entry = out.try_emplace(item.first, std::move(item.second));
                if (!entry.second) *entry.first->second.data += *item.second.data;
            }
        };
        {
            // Reuse X for the direct term and the weighted intermediate H.
            auto x = products(c, false, g, false, compound, ao_, ao_);
            auto direct = Pair2D::detail::slots(grid);
            auto h = Pair2D::weight_x(grid, ao_, aux_, c, w, g, weights, std::move(x), direct);
            out = Pair2D::detail::release(grid, direct);
            add(products(h, false, c, false, ao_, compound, ao_));
        }

        const Loop3::Dims dims{aux_, ao_, ao_};
        auto t = [&] {
            auto y = products(g, false, c, true, ao_, ao_, compound);
            return Loop3::detail::close_right(grid, dims, dims, y, w, false);
        }();
        add(products(c, true, t, false, ao_, compound, ao_));
    }

    void set_field(const std::string &prefix, char role, const std::string &suffix,
                   const Native &input, double threshold) {
        auto tiles = screened_tiles(prefix, input, threshold, role == 'C' ? 3 : 2);
        for (auto it = tiles.begin(); it != tiles.end();) {
            auto& t = it->second;
            // The dense representation previously dropped all-zero blocks on
            // conversion to pairs, even for a negative screening threshold.
            if (threshold < 0 && std::all_of(t.ptr(), t.ptr() + t.shape.get_shape_all(),
                                             [](double value) { return value == 0.0; })) {
                it = tiles.erase(it);
            } else {
                // Preserve the original setter's snapshot if the owner is also
                // the input sender (Tensor copies can share their storage).
                if (!t.data.unique()) t = t.copy();
                ++it;
            }
        }
        inputs_.insert_or_assign(prefix + suffix, std::move(tiles));
    }
};
} // namespace RI
