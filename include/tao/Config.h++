#pragma once

#include "tao/Core.h++"

#include <cstdint>
#include <string>
#include <vector>

namespace tao {
struct Config {
    static constexpr int bins = 2400;
    static constexpr double energy_min_mev = 0;
    static constexpr double energy_max_mev = 12;
    static constexpr double bin_width_mev = 0.005;
    double threshold_mev{};
    double ls_radius_mm = 900;
    double ls_density_g_cm3 = 0.916;
    double hydrogen_mass_fraction = 0.1201;
    std::string ls_composition = "hc";
    double gd_mass_fraction = 0.001;
    double source_radius_mm = 800;
    double acrylic_thickness_mm = 0;
    double buffer_thickness_mm = 0;
    std::string acrylic_material = "G4_PLEXIGLASS";
    std::string buffer_material = "G4_WATER";
    double world_radius_mm = 1200;
    double cut_mm = 0.1;
    double max_step_mm = 1;
    std::string source = "uniform";
    std::string scoring = "ls";
    std::string energy_sampling = "uniform";
    std::string em = "option4";
    std::string annihilation = "native";
    std::string mode = "positron";
    double prompt_window_ns = 200;
    bool vertex_shell_given = false;
    double vertex_shell_low_mm = 0;
    double vertex_shell_high_mm = 0;
    bool tn_band_given = false;
    double tn_band_low = 0;
    double tn_band_high = 1;
    std::string ibd_table;
    std::string source_table;
    double proposal_flat_fraction = 0;
    std::string neutrino_source = "isotropic";
    Vec3 beam_direction{1,0,0};
    Vec3 reactor_center_mm{-43200,0,0};
    Vec3 core_axis{0,0,1};
    double core_radius_mm = 1850;
    double core_height_mm = 4200;
    std::uint64_t events = 0;
    [[nodiscard]] bool has_neutron() const noexcept { return mode == "ibd" || mode == "ibd-forward"; }
    bool save_events = false;
    bool trace_energy_violations = false;
    bool vis = false;
    std::string vis_macro;
    std::string ui; // "" headless; "qt" = interactive G4UIQt session panel
    bool help = false;
    std::uint64_t events_per_bin = 1000;
    long seed = 12345;
    std::string job_id = "";
    std::string output = "tao_leakage.root";
    std::vector<int> input_bins;
};
[[nodiscard]] Config parse_config(int argc, char** argv);
[[nodiscard]] std::string usage();

// Resolved LS element mass fractions, in the order the material is built.
struct ElementFraction {
    const char* symbol;
    double mass_fraction;
};
// ls_composition "hc":   H + C only (baseline; remainder after H is carbon).
// ls_composition "gdls": LAB+PPO+bis-MSB+Gd recipe — H at the official mass ratio,
//   trace N/O and Gd from the recipe (Gd loading set by gd_mass_fraction), remainder C.
[[nodiscard]] std::vector<ElementFraction> ls_element_fractions(const Config& c);
} // namespace tao
