#include "tao/Core.hpp"

#include <cmath>
#include <stdexcept>

namespace tao {
double Vec3::norm2() const noexcept { return x * x + y * y + z * z; }

int input_bin(double energy, std::size_t bins, double max_energy) {
    if (!std::isfinite(energy) || bins == 0 || bins > 100000 || !(max_energy > 0) || !std::isfinite(max_energy)) {
        throw std::invalid_argument("invalid input axis/energy");
    }
    if (energy < 0) return -1;
    if (energy >= max_energy) return static_cast<int>(bins);
    return static_cast<int>(std::floor(energy / (max_energy / static_cast<double>(bins))));
}
} // namespace tao
