#pragma once

#include "Pair2D_Grid.h"
#include <numeric>

namespace RI {
namespace Pair2D {
namespace detail {

// Propose an order by placing large AO x auxiliary blocks in the least loaded
// cyclic slots. The caller decides whether to use the proposed order.
inline Pair2D_Grid::Atoms basis_atom_order(const Pair2D_Grid::Atoms& atoms, int nr, int nc,
                                          const std::map<int,std::size_t>& ao,
                                          const std::map<int,std::size_t>& aux) {
    if (atoms.size() <= 2 || (nr == 1 && nc == 1)) return atoms;
    const int first = atoms.front();
    if (std::all_of(atoms.begin(),atoms.end(),[&](int a) {
        return ao.at(a) == ao.at(first) && aux.at(a) == aux.at(first);
    })) return atoms;

    auto weight = [&](int a) { return static_cast<long double>(ao.at(a)) * aux.at(a); };
    auto largest_first = atoms;
    std::stable_sort(largest_first.begin(),largest_first.end(),[&](int a, int b) {
        return weight(a) > weight(b);
    });
    // Slots with the same residue have identical row and column owners.
    const std::size_t stride = std::lcm(nr,nc); // at most the communicator size
    std::vector<std::size_t> next(std::min(stride,atoms.size()));
    std::iota(next.begin(),next.end(),std::size_t{0});
    std::vector<long double> row_load(nr), col_load(nc);
    auto balanced = atoms;
    for (int atom : largest_first) {
        std::size_t best = 0;
        long double lowest = std::numeric_limits<long double>::infinity();
        for (std::size_t i = 0; i < next.size(); ++i) {
            if (next[i] >= atoms.size()) continue;
            const auto load = nr * row_load[i % nr] + nc * col_load[i % nc];
            if (load < lowest) { best = i; lowest = load; }
        }
        balanced[next[best]] = atom;
        next[best] += stride;
        row_load[best % nr] += weight(atom);
        col_load[best % nc] += weight(atom);
    }
    return balanced;
}

} // namespace detail
} // namespace Pair2D
} // namespace RI
