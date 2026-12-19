#pragma once

#include <string>
#include <vector>

namespace tao {
struct ForwardSample {
    double enu_mev;
    double cosine_lab;
    double positron_kinetic_mev;
    double neutron_kinetic_mev;
    double positron_momentum_mev;
    double neutron_momentum_mev;
    double weight;
};

// Immutable, owns its tables after the ROOT input file is closed. No hidden RNG.
class IBDSourceSampler {
public:
    explicit IBDSourceSampler(const std::string& path);
    [[nodiscard]] ForwardSample sample(double mixture_u, double energy_u,
                                       double angle_u, double proposal_flat_fraction) const;
    [[nodiscard]] const std::string& manifest() const noexcept { return manifest_; }
    [[nodiscard]] double energy_min() const noexcept { return edges_.front(); }
    [[nodiscard]] double energy_max() const noexcept { return edges_.back(); }
    [[nodiscard]] double energy_density(double enu_mev) const;
    [[nodiscard]] double angle_cdf(double enu_mev, double cosine_lab) const;
    // Uses the actual linked Geant4 electron/proton/neutron masses, in MeV.
    [[nodiscard]] static ForwardSample kinematics(double enu_mev, double cosine_lab,
                                                  double weight = 1.0);
private:
    [[nodiscard]] double invert_energy(double u) const;
    [[nodiscard]] double invert_angle(double enu_mev, double u) const;
    [[nodiscard]] double angle_node_cdf(double enu_mev, std::size_t cosine_node) const;
    std::vector<double> edges_, probabilities_, energy_cdf_;
    std::vector<double> energy_nodes_, cosine_nodes_, angle_cdfs_;
    std::string manifest_;
};
} // namespace tao
