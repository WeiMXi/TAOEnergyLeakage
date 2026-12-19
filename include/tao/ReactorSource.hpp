#pragma once

#include "tao/Core.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace tao {
struct ReactorSourceConfig {
    std::string model = "isotropic";
    Vec3 beam_direction{1, 0, 0};
    Vec3 center_mm{-43200, 0, 0};
    Vec3 axis{0, 0, 1};
    double radius_mm = 1850, height_mm = 4200, vertex_radius_mm = 800;
};
struct ReactorSample {
    Vec3 vertex_mm, neutrino_direction, emission_mm;
    double baseline_mm = 0;
    bool has_emission = false;
    std::uint64_t attempts = 1;
};

// Spatial sampling only: no internal RNG, energy spectrum, oscillation weights,
// Geant4, or ROOT. The caller supplies independent uniforms in [0,1).
//
// isotropic: uniform-volume vertex (radius, z, phi), then direction (z, phi).
// parallel: the same vertex and TWO discarded direction uniforms, keeping the
//           historical angular-offset RNG schedule, then the fixed beam.
// point/cylinder: uniform vertex AND emission are redrawn together until a
//                (minimum_baseline / baseline)^2 rejection test accepts.
// The accepted joint density is proportional to 1/|vertex-emission|^2; keeping
// the emission fixed across retries would incorrectly preserve its uniform
// marginal. Isotropic/parallel have no emission or physical baseline (zero).
class ReactorSource {
public:
    explicit ReactorSource(ReactorSourceConfig config);
    [[nodiscard]] const ReactorSourceConfig& config() const noexcept { return config_; }
    [[nodiscard]] double minimum_baseline_mm() const noexcept { return minimum_baseline_mm_; }
    [[nodiscard]] ReactorSample sample(const std::function<double()>& uniform) const;
    static constexpr std::uint64_t maximum_attempts = 1000000;

private:
    enum class Model { isotropic, parallel, point, cylinder };
    ReactorSourceConfig config_;
    Model model_{};
    double minimum_baseline_mm_{};
    Vec3 transverse_u_{}, transverse_v_{};
};
} // namespace tao
