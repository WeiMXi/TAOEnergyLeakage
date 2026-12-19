#pragma once

#include "tao/Core.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tao {
struct Config {
    static constexpr int bins = 2400;
    static constexpr double energy_min_mev = 0;
    static constexpr double energy_max_mev = 12;
    static constexpr double bin_width_mev = 0.005;

    double ls_radius_mm = 900;
    double ls_density_g_cm3 = 0.916;
    double hydrogen_mass_fraction = 0.1201;
    std::string ls_composition = "gdls";
    double gd_mass_fraction = 0.001;
    double source_radius_mm = 800;
    double world_radius_mm = 1200;
    double cut_mm = 0.1;
    double max_step_mm = 1;

    std::string mode = "ibd-forward";
    double prompt_window_ns = 200;
    std::string source_table;
    double proposal_flat_fraction = 0.5;
    std::string neutrino_source = "cylinder";
    Vec3 beam_direction{1, 0, 0};
    Vec3 reactor_center_mm{-43200, 0, 0};
    Vec3 core_axis{0, 0, 1};
    double core_radius_mm = 1850;
    double core_height_mm = 4200;

    std::uint64_t events = 0;
    bool save_events = true;
    bool help = false;
    long seed = 12345;
    std::string job_id;
    std::string output;
};

// Resolved LS element mass fractions, in the order the material is built.
struct ElementFraction {
    const char* symbol;
    double mass_fraction;
};

// ls_composition "hc":   H + C only (baseline; remainder after H is carbon).
// ls_composition "gdls": LAB+PPO+bis-MSB+Gd recipe — H at the fixed mass ratio,
//   trace N/O and Gd from the recipe (Gd loading set by gd_mass_fraction), remainder C.
[[nodiscard]] std::vector<ElementFraction> ls_element_fractions(const Config& c);
} // namespace tao
