#include "tao/IBDSourceSampler.h++"

#include <G4Electron.hh>
#include <G4Neutron.hh>
#include <G4Proton.hh>
#include <G4SystemOfUnits.hh>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TObjString.h>
#include <TParameter.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tao {
namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("IBD source: " + message);
}
template<class T> T& object(TFile& file, const char* name) {
    auto* result = dynamic_cast<T*>(file.Get(name));
    require(result != nullptr, std::string("missing or wrong type: ") + name);
    return *result;
}
const std::array<double, 3>& masses() {
    static const std::array<double, 3> values{
        G4Electron::Definition()->GetPDGMass() / MeV,
        G4Proton::Definition()->GetPDGMass() / MeV,
        G4Neutron::Definition()->GetPDGMass() / MeV};
    return values;
}
void uniform(double value) {
    if (!std::isfinite(value) || value < 0 || value >= 1)
        throw std::invalid_argument("IBD uniform must be finite in [0,1)");
}
void index_axis(const TAxis& axis, int nodes) {
    require(axis.GetNbins() == nodes && axis.GetXmin() == 0 && axis.GetXmax() == nodes,
            "node histogram axes must be index axes [0,N]");
    for (int i = 1; i <= nodes; ++i)
        require(axis.GetBinLowEdge(i) == i - 1 && axis.GetBinUpEdge(i) == i,
                "node index axis must have unit-width bins");
}
void target_axis(const TAxis& axis) {
    require(axis.GetNbins() == 2400 && axis.GetXmin() == 0 && axis.GetXmax() == 12,
            "target axes must be 2400 uniform bins over [0,12] MeV");
    for (int i = 1; i <= 2400; ++i)
        require(std::abs(axis.GetBinLowEdge(i) - (i - 1) * 0.005) < 1e-12,
                "noncanonical target axis");
}
std::size_t lower_interval(const std::vector<double>& nodes, double value) {
    const auto upper = std::upper_bound(nodes.begin(), nodes.end(), value);
    if (upper == nodes.end()) return nodes.size() - 2;
    return static_cast<std::size_t>(upper - nodes.begin() - 1);
}
} // namespace

IBDSourceSampler::IBDSourceSampler(const std::string& path) {
    std::unique_ptr<TFile> file(TFile::Open(path.c_str(), "READ"));
    require(file && !file->IsZombie(), "cannot open " + path);
    const auto& probability = object<TH1D>(*file, "EnuProbability");
    const int n = probability.GetNbinsX();
    require(n >= 1, "empty energy support");
    require(probability.GetBinContent(0) == 0 && probability.GetBinContent(n + 1) == 0,
            "energy probability flow must be zero");
    edges_.resize(static_cast<std::size_t>(n) + 1);
    probabilities_.resize(static_cast<std::size_t>(n));
    energy_cdf_.assign(static_cast<std::size_t>(n) + 1, 0);
    for (int i = 0; i <= n; ++i) {
        edges_[static_cast<std::size_t>(i)] = i == n ? probability.GetXaxis()->GetXmax()
                                                  : probability.GetXaxis()->GetBinLowEdge(i + 1);
        require(std::isfinite(edges_[static_cast<std::size_t>(i)]), "nonfinite energy edge");
        if (i > 0) require(edges_[static_cast<std::size_t>(i)] > edges_[static_cast<std::size_t>(i - 1)],
                           "energy edges not strictly increasing");
        if (i < n) {
            const double p = probability.GetBinContent(i + 1);
            require(std::isfinite(p) && p >= 0, "invalid energy interval probability");
            probabilities_[static_cast<std::size_t>(i)] = p;
            energy_cdf_[static_cast<std::size_t>(i) + 1] = energy_cdf_[static_cast<std::size_t>(i)] + p;
        }
    }
    require(std::abs(energy_cdf_.back() - 1) <= 1e-10, "energy probabilities do not sum to one");
    // Keep the stored interval probabilities unchanged: this is also the proposal density.
    energy_cdf_.back() = 1;
    const auto actual = masses();
    const std::array<const char*, 3> names{"Masses/electron", "Masses/proton", "Masses/neutron"};
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double stored = object<TParameter<double>>(*file, names[i]).GetVal();
        require(std::isfinite(stored) && std::abs(stored - actual[i]) <= 1e-8,
                std::string("mass incompatible with linked Geant4: ") + names[i]);
    }
    const double threshold = ((actual[2] + actual[0]) * (actual[2] + actual[0]) - actual[1] * actual[1])
                             / (2 * actual[1]);
    require(energy_min() > threshold, "energy support must be above the exact kinematic threshold");
    const auto& energy = object<TH1D>(*file, "AngleEnergyNodes");
    const auto& cosine = object<TH1D>(*file, "AngleCosineNodes");
    const auto& angular = object<TH2D>(*file, "AngleCDF");
    const int ne = energy.GetNbinsX(), nc = cosine.GetNbinsX();
    require(ne >= 2 && nc >= 2, "angle CDF needs at least two nodes per axis");
    index_axis(*energy.GetXaxis(), ne);
    index_axis(*cosine.GetXaxis(), nc);
    index_axis(*angular.GetXaxis(), ne);
    index_axis(*angular.GetYaxis(), nc);
    energy_nodes_.resize(static_cast<std::size_t>(ne));
    cosine_nodes_.resize(static_cast<std::size_t>(nc));
    for (int i = 0; i < ne; ++i) {
        const double e = energy.GetBinContent(i + 1);
        require(std::isfinite(e) && (i == 0 || e > energy_nodes_[static_cast<std::size_t>(i - 1)]),
                "angle energy nodes not finite/increasing");
        energy_nodes_[static_cast<std::size_t>(i)] = e;
    }
    for (int j = 0; j < nc; ++j) {
        const double c = cosine.GetBinContent(j + 1);
        require(std::isfinite(c) && (j == 0 || c > cosine_nodes_[static_cast<std::size_t>(j - 1)]),
                "angle cosine nodes not finite/increasing");
        cosine_nodes_[static_cast<std::size_t>(j)] = c;
    }
    require(energy_nodes_.front() == energy_min() && energy_nodes_.back() == energy_max(),
            "angle energy endpoints do not match energy support");
    require(cosine_nodes_.front() == -1 && cosine_nodes_.back() == 1,
            "angle cosine endpoints must be -1 and +1");
    angle_cdfs_.resize(static_cast<std::size_t>(ne) * static_cast<std::size_t>(nc));
    for (int i = 0; i < ne; ++i) {
        double previous = 0;
        for (int j = 0; j < nc; ++j) {
            const double f = angular.GetBinContent(i + 1, j + 1);
            require(std::isfinite(f) && f >= previous && f <= 1 && f >= 0,
                    "angular CDF is not finite/nondecreasing in [0,1]");
            if (j == 0) require(f == 0, "angular CDF first endpoint must be zero");
            if (j == nc - 1) require(f == 1, "angular CDF last endpoint must be one");
            angle_cdfs_[static_cast<std::size_t>(i) * static_cast<std::size_t>(nc) + static_cast<std::size_t>(j)] = f;
            previous = f;
        }
    }
    for (int i = 0; i <= ne + 1; ++i)
        require(angular.GetBinContent(i, 0) == 0 && angular.GetBinContent(i, nc + 1) == 0,
                "angular CDF has nonzero flow");
    for (int j = 0; j <= nc + 1; ++j)
        require(angular.GetBinContent(0, j) == 0 && angular.GetBinContent(ne + 1, j) == 0,
                "angular CDF has nonzero flow");
    manifest_ = object<TObjString>(*file, "Metadata/manifest").GetString().Data();
    const auto metadata = nlohmann::json::parse(manifest_);
    require(metadata.is_object() && metadata.at("source_schema_version") == 2 &&
            metadata.at("angle_frame") == "lab_neutrino_positron_cosine" &&
            metadata.at("energy_density") == "piecewise_constant_interval_mass_over_width",
            "manifest schema, lab-angle frame or energy-density convention mismatch");
    require(metadata.at("isotopes") == nlohmann::json::array({"U235","U238","Pu239","Pu241"}) &&
            metadata.at("fission_weights") == nlohmann::json::array({0.58,0.07,0.30,0.05}),
            "unexpected isotope order or fission fractions");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const std::array<const char*, 3> labels{"electron", "proton", "neutron"};
        const double value = metadata.at("mass_mev").at(labels[i]).get<double>();
        require(std::isfinite(value) && std::abs(value - actual[i]) <= 1e-8,
                "manifest masses incompatible with linked Geant4");
    }
    const auto& prompt = object<TH1D>(*file, "TargetPrompt");
    const auto& intrinsic = object<TH1D>(*file, "TargetIntrinsic");
    const auto& joint = object<TH2D>(*file, "TargetJoint");
    target_axis(*prompt.GetXaxis()); target_axis(*intrinsic.GetXaxis());
    target_axis(*joint.GetXaxis()); target_axis(*joint.GetYaxis());
    std::vector<double> columns(2402, 0);
    double total = 0;
    for (int x = 0; x <= 2401; ++x) {
        double row = 0;
        for (int y = 0; y <= 2401; ++y) {
            const double p = joint.GetBinContent(x, y);
            require(std::isfinite(p) && p >= 0, "invalid TargetJoint probability");
            row += p;
            columns[static_cast<std::size_t>(y)] += p;
        }
        const double p = prompt.GetBinContent(x);
        require(std::isfinite(p) && p >= 0 && std::abs(row - p) <= 1e-10,
                "TargetPrompt does not match TargetJoint row sum");
        total += row;
    }
    for (int y = 0; y <= 2401; ++y) {
        const double p = intrinsic.GetBinContent(y);
        require(std::isfinite(p) && p >= 0 && std::abs(columns[static_cast<std::size_t>(y)] - p) <= 1e-10,
                "TargetIntrinsic does not match TargetJoint column sum");
    }
    require(std::abs(total - 1) <= 1e-9, "theoretical targets including flow must sum to one");
    for (const double e : {energy_min(), energy_max()})
        for (const double c : {-1.0, 0.0, 1.0}) (void)kinematics(e, c);
}

double IBDSourceSampler::energy_density(double enu) const {
    if (!std::isfinite(enu)) throw std::invalid_argument("nonfinite neutrino energy");
    if (enu < energy_min() || enu > energy_max()) return 0;
    const auto i = lower_interval(edges_, enu);
    return probabilities_[i] / (edges_[i + 1] - edges_[i]);
}
double IBDSourceSampler::invert_energy(double u) const {
    const auto upper = std::upper_bound(energy_cdf_.begin(), energy_cdf_.end(), u);
    const auto i = static_cast<std::size_t>(upper - energy_cdf_.begin() - 1);
    require(i < probabilities_.size() && probabilities_[i] > 0, "invalid inverse energy CDF interval");
    return edges_[i] + (u - energy_cdf_[i]) / probabilities_[i] * (edges_[i + 1] - edges_[i]);
}
double IBDSourceSampler::angle_node_cdf(double enu, std::size_t j) const {
    const auto i = lower_interval(energy_nodes_, enu);
    const double t = (enu - energy_nodes_[i]) / (energy_nodes_[i + 1] - energy_nodes_[i]);
    const auto nc = cosine_nodes_.size();
    return std::lerp(angle_cdfs_[i * nc + j], angle_cdfs_[(i + 1) * nc + j], t);
}
double IBDSourceSampler::angle_cdf(double enu, double cosine) const {
    if (!std::isfinite(enu) || enu < energy_min() || enu > energy_max() || !std::isfinite(cosine))
        throw std::invalid_argument("angular CDF argument outside energy support or nonfinite");
    if (cosine <= -1) return 0;
    if (cosine >= 1) return 1;
    const auto j = lower_interval(cosine_nodes_, cosine);
    const double t = (cosine - cosine_nodes_[j]) / (cosine_nodes_[j + 1] - cosine_nodes_[j]);
    return std::lerp(angle_node_cdf(enu, j), angle_node_cdf(enu, j + 1), t);
}
double IBDSourceSampler::invert_angle(double enu, double u) const {
    std::size_t lo = 0, hi = cosine_nodes_.size() - 1;
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        if (angle_node_cdf(enu, mid) <= u) lo = mid;
        else hi = mid;
    }
    const double f0 = angle_node_cdf(enu, lo), f1 = angle_node_cdf(enu, hi);
    require(f1 > f0, "invalid inverse angular CDF interval");
    return std::lerp(cosine_nodes_[lo], cosine_nodes_[hi], (u - f0) / (f1 - f0));
}
ForwardSample IBDSourceSampler::sample(double mixture_u, double energy_u, double angle_u, double eta) const {
    uniform(mixture_u); uniform(energy_u); uniform(angle_u);
    if (!std::isfinite(eta) || eta < 0 || eta > 1)
        throw std::invalid_argument("IBD proposal flat fraction must be in [0,1]");
    const double enu = mixture_u < eta ? std::lerp(energy_min(), energy_max(), energy_u)
                                       : invert_energy(energy_u);
    const double p = energy_density(enu);
    const double q = (1 - eta) * p + eta / (energy_max() - energy_min());
    require(q > 0 && std::isfinite(q), "invalid proposal density");
    const double weight = eta == 0 ? 1 : p / q;
    return kinematics(enu, invert_angle(enu, angle_u), weight);
}
ForwardSample IBDSourceSampler::kinematics(double enu, double cosine, double weight) {
    if (!std::isfinite(enu) || enu <= 0 || !std::isfinite(cosine) || cosine < -1 || cosine > 1 ||
        !std::isfinite(weight) || weight < 0) throw std::invalid_argument("invalid IBD kinematics arguments");
    const auto mass = masses();
    const long double me = mass[0], mp = mass[1], mn = mass[2];
    const long double e = enu, c = cosine, a = mp + e, b = e * c;
    const long double k = ((mp - mn) * (mp + mn) + 2 * mp * e + me * me) / 2;
    const long double d = a * a - b * b;
    const long double discriminant = k * k - me * me * d;
    require(d > 0 && discriminant >= 0, "no physical lab-angle kinematic root");
    const long double ee = (a * k + b * std::sqrt(discriminant)) / d;
    require(ee >= me, "positron energy below its mass");
    const long double pe = std::sqrt(ee * ee - me * me);
    require(std::abs(a * ee - b * pe - k) <= 1e-8L, "unsquared lab equation failed");
    const long double tn = e - ee - (mn - mp);
    require(tn >= 0, "negative neutron kinetic energy");
    const long double pn = std::sqrt(e * e + pe * pe - 2 * e * pe * c);
    require(std::abs(std::hypot(mn, pn) - mn - tn) <= 1e-8L,
            "neutron four-momentum closure failed");
    const long double pn_energy = std::sqrt(tn * (tn + 2 * mn));
    require(std::abs(pn - pn_energy) <= 1e-8L, "neutron momentum mismatch");
    return {enu, cosine, static_cast<double>(ee - me), static_cast<double>(tn),
            static_cast<double>(pe), static_cast<double>(pn), weight};
}
} // namespace tao
