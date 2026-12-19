#include "tao/Config.hpp"

#include <stdexcept>

namespace tao {
std::vector<ElementFraction> ls_element_fractions(const Config& c) {
    if (c.ls_composition == "hc") {
        return {{"H", c.hydrogen_mass_fraction}, {"C", 1.0 - c.hydrogen_mass_fraction}};
    }
    if (c.ls_composition != "gdls") {
        throw std::invalid_argument("unknown ls_composition: " + c.ls_composition + " (expected gdls or hc)");
    }
    // GdLS recipe (LAB solvent + PPO + bis-MSB + Gd complex), mass fractions:
    //   H fixed at 0.1201, trace N/O from ~3 g/L PPO and the Gd ligand shell,
    //   Gd from gd_mass_fraction (default 0.1 wt%), C = remainder.
    const double nitrogen = 0.0004;
    const double oxygen = 0.0009;
    const double gd = c.gd_mass_fraction;
    const double carbon = 1.0 - c.hydrogen_mass_fraction - nitrogen - oxygen - gd;
    if (!(carbon > 0.0)) {
        throw std::invalid_argument("invalid GdLS mass fractions: carbon remainder must be positive");
    }
    return {{"H", c.hydrogen_mass_fraction}, {"C", carbon}, {"N", nitrogen},
            {"O", oxygen}, {"Gd", gd}};
}
} // namespace tao
