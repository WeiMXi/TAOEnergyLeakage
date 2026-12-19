#pragma once

#include <cstddef>

namespace tao {
struct Vec3 {
    double x{}, y{}, z{};
    [[nodiscard]] double norm2() const noexcept;
};

[[nodiscard]] int input_bin(double energy, std::size_t bins = 2400, double max_energy = 12.0);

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
