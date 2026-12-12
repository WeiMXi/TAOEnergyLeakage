#include "tao/ReactorSource.h++"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace tao {
namespace {
bool finite(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
double norm(Vec3 v) noexcept {
    return std::hypot(v.x, v.y, v.z);
}
Vec3 normalized(Vec3 v, const char* label) {
    const double length = norm(v);
    if (!finite(v) || !std::isfinite(length) || !(length > 0)) {
        throw std::invalid_argument(std::string(label) + " must have finite components and finite nonzero norm");
    }
    // Scaling before the final hypot also keeps subnormal input vectors unit
    // length: their unscaled hypot may have only one or two bits of precision.
    const double scale = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    const Vec3 scaled{v.x/scale, v.y/scale, v.z/scale};
    const double scaled_length = norm(scaled);
    return {scaled.x/scaled_length, scaled.y/scaled_length, scaled.z/scaled_length};
}
Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
void positive_finite(double value, const char* label) {
    if (!std::isfinite(value) || !(value > 0)) {
        throw std::invalid_argument(std::string(label) + " must be positive and finite");
    }
}
double draw(const std::function<double()>& uniform) {
    const double u = uniform();
    if (!std::isfinite(u) || !(u >= 0 && u < 1)) {
        throw std::invalid_argument("reactor source uniform generator must return finite values in [0,1)");
    }
    return u;
}
Vec3 isotropic(const std::function<double()>& uniform) {
    const double z = 2*draw(uniform) - 1;
    const double phi = 2*std::numbers::pi*draw(uniform);
    const double radial = std::sqrt(std::max(0.0, 1-z*z));
    return {radial*std::cos(phi), radial*std::sin(phi), z};
}
Vec3 vertex(const std::function<double()>& uniform, double radius_mm) {
    // Do not combine these calls into function arguments: draw order is public
    // reproducibility behavior, and argument evaluation order is unspecified.
    const double radius = radius_mm*std::cbrt(draw(uniform));
    const Vec3 direction = isotropic(uniform);
    return {radius*direction.x, radius*direction.y, radius*direction.z};
}
} // namespace

ReactorSource::ReactorSource(ReactorSourceConfig config): config_(std::move(config)) {
    positive_finite(config_.vertex_radius_mm, "reactor vertex radius");
    if (config_.model == "isotropic") {
        model_ = Model::isotropic;
        return;
    }
    if (config_.model == "parallel") {
        model_ = Model::parallel;
        config_.beam_direction = normalized(config_.beam_direction, "reactor beam direction");
        return;
    }
    if (config_.model == "point") {
        model_ = Model::point;
    } else if (config_.model == "cylinder") {
        model_ = Model::cylinder;
        positive_finite(config_.radius_mm, "reactor cylinder radius");
        positive_finite(config_.height_mm, "reactor cylinder height");
        config_.axis = normalized(config_.axis, "reactor cylinder axis");
        // Cross with the least-aligned coordinate axis: deterministic and far
        // from the parallel-vector degeneracy for every finite unit axis.
        const Vec3 a = config_.axis;
        const Vec3 reference = std::abs(a.x) <= std::abs(a.y) && std::abs(a.x) <= std::abs(a.z)
            ? Vec3{1, 0, 0} : (std::abs(a.y) <= std::abs(a.z) ? Vec3{0, 1, 0} : Vec3{0, 0, 1});
        transverse_u_ = normalized(cross(a, reference), "reactor cylinder transverse basis");
        transverse_v_ = normalized(cross(a, transverse_u_), "reactor cylinder transverse basis");
    } else {
        throw std::invalid_argument("unknown reactor source model: " + config_.model + " (expected isotropic, parallel, point, or cylinder)");
    }
    const double distance = norm(config_.center_mm);
    if (!finite(config_.center_mm) || !std::isfinite(distance)) {
        throw std::invalid_argument("reactor center must have finite components and finite norm");
    }
    const double extent = model_ == Model::cylinder ? std::hypot(config_.radius_mm, config_.height_mm/2) : 0;
    minimum_baseline_mm_ = distance - extent - config_.vertex_radius_mm;
    if (!std::isfinite(minimum_baseline_mm_) || !(minimum_baseline_mm_ > 0)) {
        throw std::invalid_argument("reactor source bounding volume must be strictly separated from the vertex sphere (minimum baseline > 0)");
    }
}

ReactorSample ReactorSource::sample(const std::function<double()>& uniform) const {
    if (!uniform) throw std::invalid_argument("reactor source requires a uniform generator");
    if (model_ == Model::isotropic || model_ == Model::parallel) {
        ReactorSample result;
        result.vertex_mm = vertex(uniform, config_.vertex_radius_mm);
        if (model_ == Model::isotropic) {
            result.neutrino_direction = isotropic(uniform);
        } else {
            // Preserve the two old isotropic nu draws, so subsequent angular
            // offsets do not shift merely because the beam model changed.
            (void)draw(uniform);
            (void)draw(uniform);
            result.neutrino_direction = config_.beam_direction;
        }
        return result;
    }
    for (std::uint64_t attempt = 1; attempt <= maximum_attempts; ++attempt) {
        ReactorSample result;
        result.attempts = attempt;
        result.has_emission = true;
        result.vertex_mm = vertex(uniform, config_.vertex_radius_mm);
        result.emission_mm = config_.center_mm;
        if (model_ == Model::cylinder) {
            const double radius = config_.radius_mm*std::sqrt(draw(uniform));
            const double phi = 2*std::numbers::pi*draw(uniform);
            const double axial = (2*draw(uniform)-1)*(config_.height_mm/2);
            const double u = radius*std::cos(phi), v = radius*std::sin(phi);
            result.emission_mm.x += u*transverse_u_.x + v*transverse_v_.x + axial*config_.axis.x;
            result.emission_mm.y += u*transverse_u_.y + v*transverse_v_.y + axial*config_.axis.y;
            result.emission_mm.z += u*transverse_u_.z + v*transverse_v_.z + axial*config_.axis.z;
        }
        const Vec3 incoming{result.vertex_mm.x-result.emission_mm.x,
                            result.vertex_mm.y-result.emission_mm.y,
                            result.vertex_mm.z-result.emission_mm.z};
        result.baseline_mm = norm(incoming);
        if (!finite(incoming) || !std::isfinite(result.baseline_mm) || !(result.baseline_mm > 0)) {
            throw std::runtime_error("reactor source sampled a nonfinite or zero baseline");
        }
        const double ratio = minimum_baseline_mm_/result.baseline_mm;
        const double acceptance = ratio*ratio;
        // The conservative geometric bound proves acceptance <= 1. Allow
        // rounding-level slack only and never clamp/renormalize the probability.
        constexpr double slack = 64*std::numeric_limits<double>::epsilon();
        if (!std::isfinite(acceptance) || acceptance < 0 || acceptance > 1+slack) {
            throw std::runtime_error("reactor source inverse-square rejection bound violated");
        }
        if (draw(uniform) < acceptance) {
            result.neutrino_direction = {incoming.x/result.baseline_mm,
                                         incoming.y/result.baseline_mm,
                                         incoming.z/result.baseline_mm};
            return result;
        }
        // A rejected event discards BOTH the vertex and emission. Sampling a
        // new vertex around a retained emission biases the source marginal.
    }
    throw std::runtime_error("reactor source rejection sampling exceeded 1000000 attempts");
}
} // namespace tao
