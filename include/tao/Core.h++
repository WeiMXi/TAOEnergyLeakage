#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace tao {
struct Vec3 {
    double x{}, y{}, z{};
    [[nodiscard]] double norm2() const noexcept;
};
// Uniform deposition along the straight pre/post segment, not an exact separation
// of continuous and discrete energy losses. Shorter steps improve this approximation.
[[nodiscard]] double sphere_fraction(Vec3 pre, Vec3 post, double radius);
[[nodiscard]] double volume_radius(double u, double radius);
struct EnergyInterval {
    double low{}, high{};
    [[nodiscard]] bool physical() const noexcept { return high > low; }
};
[[nodiscard]] EnergyInterval energy_interval(std::size_t input_bin, double width, double threshold);
[[nodiscard]] double sample_energy(EnergyInterval interval, double u, bool fixed_center);
// Uniform-volume radius inside the spherical shell [low,high]; r=(low^3+u*(high^3-low^3))^(1/3).
[[nodiscard]] double shell_radius(double u, double low, double high);
// Exact uniform-source volume weight of one vertex stratum: (high^3-low^3)/source_radius^3.
[[nodiscard]] double vertex_stratum_weight(double low, double high, double source_radius);
// Combined stratum weight of independent vertex-shell and T_n-quantile-band
// stratification: vertex_weight * (band_high - band_low). The vertex factor is
// -1 for center/shell sources (no vertex stratum volume).
[[nodiscard]] double stratum_weight(double vertex_weight, double band_low, double band_high);

// Two-body IBD kinematics nu + p -> e+ + n, all energies/masses MeV.
// Constants mirror CLHEP PhysicalConstants (pinned by tests/test_ibd.c++).
inline constexpr double ibd_electron_mass_mev = 0.510998910;
inline constexpr double ibd_proton_mass_mev = 938.272013;
inline constexpr double ibd_neutron_mass_mev = 939.56536;
// E_nu = T_e+ + T_n + (m_n - m_p + m_e)
inline constexpr double ibd_energy_release_mev =
    ibd_neutron_mass_mev - ibd_proton_mass_mev + ibd_electron_mass_mev;
// |p| for a particle of kinetic energy T and rest mass m: sqrt(T^2 + 2*T*m).
[[nodiscard]] double ibd_momentum(double kinetic_mev, double mass_mev);
[[nodiscard]] double ibd_neutrino_energy(double t_positron_mev, double t_neutron_mev);
// cos of the e+/n relative angle from momentum conservation:
// cos = (E_nu^2 - p_e^2 - p_n^2) / (2 p_e p_n). Degenerate momenta yield +/-inf.
[[nodiscard]] double ibd_cosine(double t_positron_mev, double t_neutron_mev);
[[nodiscard]] bool ibd_kinematics_allowed(double t_positron_mev, double t_neutron_mev);

struct IBDTnWindow {
    double t_n_min{}, t_n_max{};
};
// Exact two-body allowed T_n window at fixed T_e+ (|cos|<=1), closed form from
// p_e + p_n >= E_nu >= |p_e - p_n| with E_nu = T_e+ + T_n + delta:
//   b = T_e+ + delta - p_e, c = T_e+ + delta + p_e,
//   T_n,min = b^2 / (2 (m_n - b)),  T_n,max = c^2 / (2 (m_n - c)).
// Near threshold (T_e+ -> 0) the window narrows to the single point
// delta^2/(2(m_n-delta)) ~ 1.736 keV; above threshold t_n_min > 0 always, so
// T_n >= 0 is automatic and negative table quantiles are excluded by the window.
[[nodiscard]] IBDTnWindow ibd_tn_window(double t_positron_mev);

// Piecewise-linear quantile function through nodes u_j=(j+0.5)/n of a monotone
// non-decreasing row, with linear extrapolation beyond the edge nodes.
[[nodiscard]] double quantile_interpolate(std::span<const double> quantiles, double u);

struct QuantileRange {
    double u_low{}, u_high{};
    bool found{false}; // row support intersects the value range (u_low <= u_high)
};
// u subset of [0,1) whose quantile values lie in [value_low,value_high]:
// {u : Q(u) in [lo,hi]} = [u_low,u_high] for monotone rows. found=false when the
// row support misses the value range entirely (a real row/physics inconsistency).
[[nodiscard]] QuantileRange quantile_range(std::span<const double> quantiles, double value_low, double value_high);

struct IBDDraw {
    double t_neutron_mev{}, enu_mev{}, cos_angle{};
};
struct IBDDrawStats {
    std::uint64_t truncated_draws{};
    double truncated_mass{}; // u-space probability removed by truncation (diagnostic)
};
// Truncated quantile sampling. Identical target distribution to rejection
// sampling (u uniform over {u : Q(u) inside the exact two-body window}), but the
// u-range is computed first (quantile_range) and u is drawn uniformly inside it,
// so every draw is accepted — no retry loop, no clamping. The optional quantile
// band [band_low,band_high) intersects the range. T_n<0 is excluded by the
// window itself. Throws only when the row support and the kinematic window are
// disjoint, or when the band does not overlap the allowed range — true
// inconsistencies. A T_e+=0 degenerate draw (measure zero) returns the single
// kinematic value. Small consistency assertions replace the retry loop.
[[nodiscard]] IBDDraw sample_ibd_kinematics(double t_positron_mev,
                                            std::span<const double> quantile_row,
                                            const std::function<double()>& uniform,
                                            double band_low = 0.0,
                                            double band_high = 1.0,
                                            IBDDrawStats* stats = nullptr);
struct Probability {
    double value{}, variance{};
};
[[nodiscard]] Probability normalized(std::uint64_t count, std::uint64_t denominator);
[[nodiscard]] Probability normalized_weighted(double cell_w, double cell_w2, double row_w, double row_w2);
[[nodiscard]] int input_bin(double energy, std::size_t bins = 2400, double max_energy = 12.0);

struct EventData {
    double Eprompt{}, Tkin{}, Radius{};
    double EdepLS{}, EdepFV650{}, EdepFV800{}, EdepOutside{};
    double EscapeAvailable{}, KilledAtWindow{}, EnergyResidual{};
    double ClampRemovedPrompt{}, ClampRemovedWindow{}, RawEnergyResidual{};
    double Tkin_n{};
    double Enu{}, Weight = 1, CosNuPos{};
    double VertexX{}, VertexY{}, VertexZ{};
    double NuDirX{}, NuDirY{}, NuDirZ{};
    double EmissionX{}, EmissionY{}, EmissionZ{}, BaselineMM{};
    double PosDirX{}, PosDirY{}, PosDirZ{}, NeuDirX{}, NeuDirY{}, NeuDirZ{};
    bool HasEmission{};
    int InputBin{};
    bool InFV650{}, InFV800{};
};
struct Diagnostics {
    std::uint64_t invalid_events{}, energy_violations{};
    std::uint64_t tn_truncated_draws{};
    std::uint64_t spatial_attempts{}, spatial_rejections{}, spatial_accepted{};
    double tn_truncated_mass{};
    double max_positive_residual_mev{}, max_abs_residual_mev{}, max_ls_excess_mev{};
    // Steps whose Geant4-reported deposit exceeded the energy the step owned
    // (see clamp_booked_edep_mev); counted and disclosed, never silently fixed.
    std::uint64_t edep_clamped_steps{};
    std::uint64_t edep_clamped_uev{}; // total clamped-away phantom energy, micro-eV
    std::uint64_t edep_clamped_events{}, edep_clamped_prompt_uev{}, edep_clamped_window_uev{};
    double max_clamp_step_mev{}, max_abs_raw_residual_mev{};
    std::string annihilation_model;
    bool neutron_processes_verified = false;
};
class Accumulator {
public:
    explicit Accumulator(std::size_t bins = 2400, double max_energy = 12.0, bool weighted = false);
    [[nodiscard]] bool weighted() const noexcept { return weighted_; }
    [[nodiscard]] double sum_w(std::size_t matrix, std::size_t x, std::size_t y) const;
    [[nodiscard]] double sum_w2(std::size_t matrix, std::size_t x, std::size_t y) const;
    [[nodiscard]] const std::vector<double>& denominator_w(std::size_t fv) const;
    [[nodiscard]] const std::vector<double>& denominator_w2(std::size_t fv) const;
    [[nodiscard]] const std::vector<double>& generated_w() const noexcept { return generated_w_; }
    [[nodiscard]] const std::vector<double>& generated_w2() const noexcept { return generated_w2_; }
    void add(const EventData& event, bool local_scoring);
    [[nodiscard]] std::size_t bins() const noexcept { return bins_; }
    [[nodiscard]] std::size_t cells() const noexcept { return bins_ + 2; }
    [[nodiscard]] double max_energy() const noexcept { return max_energy_; }
    [[nodiscard]] std::size_t output_cell(double energy) const;
    [[nodiscard]] std::uint64_t count(std::size_t matrix, std::size_t x, std::size_t y) const;
    [[nodiscard]] const std::vector<std::uint64_t>& denominator(std::size_t fv) const;
    [[nodiscard]] const std::vector<std::uint64_t>& generated() const noexcept { return generated_; }
    [[nodiscard]] std::uint64_t total_generated() const;
    Diagnostics diagnostics;
private:
    std::size_t bins_;
    double max_energy_;
    std::array<std::vector<std::uint64_t>, 4> matrices_;
    std::array<std::vector<std::uint64_t>, 2> denominators_;
    std::vector<std::uint64_t> generated_;
    bool weighted_;
    std::array<std::vector<double>,4> matrices_w_, matrices_w2_;
    std::array<std::vector<double>,2> denominators_w_, denominators_w2_;
    std::vector<double> generated_w_, generated_w2_;
};
inline constexpr double energy_tolerance_mev = 0.001;
inline constexpr double scoring_epsilon_mm = 1e-9;
// HP elastic on thermal neutrons exchanges energy with the target's thermal
// motion (free-gas kinematics): a sub-eV step can legitimately deposit slightly
// more than its track owned, the difference coming from the thermal bath rather
// than from the bookkeeping. This floor absorbs that bath exchange while staying
// 100x tighter than the 1 keV event energy closure it protects.
inline constexpr double ledger_noise_floor_mev = 1e-5;
// Physically bookable step deposit. Geant4's low-energy heavy-ion ionisation
// (G4ionIonisation effective-charge / fluctuation path) can report a deposit
// larger than the ion's own kinetic energy when the ion stops -- physically
// impossible, an internal accounting artifact, observed up to tens of keV on
// single HP-elastic recoil nuclei. The bookable value is what the step owns
// (pre-step available minus secondaries that book themselves) plus the free-gas
// floor; anything beyond that is phantom energy and is clamped away and counted.
inline double clamp_booked_edep_mev(double raw_edep, double step_budget_mev) {
    const double budget = (step_budget_mev > 0 ? step_budget_mev : 0.0) + ledger_noise_floor_mev;
    return raw_edep > budget ? budget : raw_edep;
}
} // namespace tao
