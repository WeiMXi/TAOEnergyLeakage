#include "tao/IBDSourceSampler.hpp"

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
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void near(double a, double b, double tolerance, const std::string& message) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance,
          message + ": " + std::to_string(a) + " versus " + std::to_string(b));
}
template<class F> void rejects(F&& function, const std::string& message) {
    bool thrown = false;
    try { function(); } catch (const std::exception&) { thrown = true; }
    check(thrown, "must reject " + message);
}
struct TemporaryDirectory {
    fs::path path;
    TemporaryDirectory() {
        const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("tao-source-test-" + std::to_string(token));
        check(fs::create_directory(path), "cannot exclusively create temporary directory");
    }
    ~TemporaryDirectory() { std::error_code error; fs::remove_all(path, error); }
};
void fixture(const fs::path& path, const std::string& defect = {}) {
    TH1::AddDirectory(false); TH1::SetDefaultSumw2(false);
    const std::array<double, 4> edges{2, 3, 4, 5};
    TH1D p("EnuProbability", "", 3, edges.data());
    p.SetBinContent(1, .25); p.SetBinContent(3, defect == "normalization" ? .70 : .75);
    TH1D e("AngleEnergyNodes", "", 3, 0, 3), c("AngleCosineNodes", "", 3, 0, 3);
    const std::array<double, 3> energies{2, 3.5, 5}, cosines{-1, 0, 1};
    TH2D f("AngleCDF", "", 3, 0, 3, 3, 0, 3);
    for (int i = 0; i < 3; ++i) {
        e.SetBinContent(i + 1, energies[static_cast<std::size_t>(i)]);
        c.SetBinContent(i + 1, cosines[static_cast<std::size_t>(i)]);
        f.SetBinContent(i + 1, 1, 0);
        f.SetBinContent(i + 1, 2, .25 + .25 * i);
        f.SetBinContent(i + 1, 3, 1);
    }
    if (defect == "cdf") f.SetBinContent(2, 2, 1.1);
    if (defect == "endpoint") f.SetBinContent(1, 1, .01);
    if (defect == "nodes") e.SetBinContent(2, 1.9);
    if (defect == "axis") f.GetXaxis()->Set(3, 1, 4);
    if (defect == "energy-flow") p.SetBinContent(0, .01);
    TH1D prompt("TargetPrompt", "", 2400, 0, 12), intrinsic("TargetIntrinsic", "", 2400, 0, 12);
    TH2D joint("TargetJoint", "", 2400, 0, 12, 2400, 0, 12);
    prompt.SetBinContent(100, 1); intrinsic.SetBinContent(101, 1); joint.SetBinContent(100, 101, 1);
    if (defect == "marginal") prompt.SetBinContent(100, .9);
    TFile file(path.c_str(), "NEW"); check(!file.IsZombie(), "cannot create synthetic ROOT");
    p.Write(); e.Write(); c.Write(); f.Write(); prompt.Write(); intrinsic.Write(); joint.Write();
    file.mkdir("Masses")->cd();
    TParameter<double>("electron", G4Electron::Definition()->GetPDGMass() / MeV + (defect == "mass" ? 1e-6 : 0)).Write();
    TParameter<double>("proton", G4Proton::Definition()->GetPDGMass() / MeV).Write();
    TParameter<double>("neutron", G4Neutron::Definition()->GetPDGMass() / MeV).Write();
    file.mkdir("Metadata")->cd();
    nlohmann::json manifest{{"source_schema_version", 2},
        {"isotopes", {"U235","U238","Pu239","Pu241"}},
        {"fission_weights", {0.58,0.07,0.30,0.05}},
        {"angle_frame", "lab_neutrino_positron_cosine"},
        {"energy_density", "piecewise_constant_interval_mass_over_width"},
        {"mass_mev", {{"electron", G4Electron::Definition()->GetPDGMass() / MeV},
                      {"proton", G4Proton::Definition()->GetPDGMass() / MeV},
                      {"neutron", G4Neutron::Definition()->GetPDGMass() / MeV}}}};
    if (defect == "manifest") manifest = nlohmann::json::object();
    if (defect == "frame") manifest["angle_frame"] = "cms";
    if (defect == "mixture") manifest["fission_weights"][0] = 0.57;
    const std::string text = defect == "invalid-json" ? "{\"sources\" broken}" : manifest.dump();
    TObjString(text.c_str()).Write("manifest"); file.Close();
}
void closure(const tao::ForwardSample& s) {
    const double me = G4Electron::Definition()->GetPDGMass() / MeV;
    const double mp = G4Proton::Definition()->GetPDGMass() / MeV;
    const double mn = G4Neutron::Definition()->GetPDGMass() / MeV;
    const double ee = s.positron_kinetic_mev + me;
    const double k = ((mp - mn) * (mp + mn) + 2 * mp * s.enu_mev + me * me) / 2;
    near((mp + s.enu_mev) * ee - s.enu_mev * s.cosine_lab * s.positron_momentum_mev, k, 1e-8,
         "unsquared lab kinematics");
    near(s.enu_mev + mp, ee + mn + s.neutron_kinetic_mev, 1e-10, "energy closure");
    near(std::sqrt(s.enu_mev * s.enu_mev + s.positron_momentum_mev * s.positron_momentum_mev -
                   2 * s.enu_mev * s.positron_momentum_mev * s.cosine_lab), s.neutron_momentum_mev,
         1e-8, "neutron vector momentum closure");
    near(std::sqrt(s.neutron_kinetic_mev * (s.neutron_kinetic_mev + 2 * mn)),
         s.neutron_momentum_mev, 1e-8, "neutron mass-shell momentum");
    near(s.positron_kinetic_mev + 2 * me + s.neutron_kinetic_mev,
         s.enu_mev - (mn - mp - me), 1e-10, "intrinsic energy identity");
}
void synthetic_tests() {
    TemporaryDirectory tmp;
    const auto good = tmp.path / "good.root";
    fixture(good);
    const tao::IBDSourceSampler source(good.string());
    fs::remove(good); // Data and metadata must survive input file closure/deletion.
    near(source.energy_min(), 2, 0, "support minimum"); near(source.energy_max(), 5, 0, "support maximum");
    near(source.energy_density(2.5), .25, 0, "piecewise density first interval");
    near(source.energy_density(3.5), 0, 0, "piecewise density zero interval");
    near(source.energy_density(4.5), .75, 0, "piecewise density last interval");
    near(source.energy_density(1), 0, 0, "outside support density");
    near(source.sample(.9, .125, .5, 0).enu_mev, 2.5, 1e-14, "continuous energy inverse CDF");
    near(source.sample(.9, .625, .5, 0).enu_mev, 4.5, 1e-14, "continuous energy inverse CDF second positive interval");
    near(source.sample(.9, .25, .5, 0).enu_mev, 4, 0, "CDF plateau skips zero-mass interval");
    near(source.angle_cdf(2.75, 0), .375, 1e-14, "energy interpolated angular CDF");
    near(source.angle_cdf(2.75, -.5), .1875, 1e-14, "continuous cosine CDF");
    const auto continuous = source.sample(0, .25, .1875, 1); // E=2.75
    near(continuous.cosine_lab, -.5, 1e-14, "continuous angular inversion");
    near(source.sample(0, .5, .5, 1).weight, 0, 0, "zero target proposal stays zero weight");
    near(source.sample(0, .1, .5, 1).weight, .75, 1e-14, "eta=1 p/q");
    near(source.sample(0, .9, .5, 1).weight, 2.25, 1e-14, "eta=1 last interval p/q");
    near(source.sample(.9, .1, .5, .5).weight, .25 / (.5 * .25 + .5 / 3), 1e-14, "mixture p/q exact stored density");
    for (double u : {0.0, .125, .249, .25, .625, std::nextafter(1.0, 0.0)}) {
        const auto s = source.sample(.9, u, .312, 0);
        near(s.weight, 1, 0, "analog exactly unit weight"); closure(s);
        near(source.angle_cdf(s.enu_mev, s.cosine_lab), .312, 1e-13, "CDF inverse identity");
    }
    for (double invalid : {-1.0, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
        rejects([&] { (void)source.sample(invalid, .5, .5, 0); }, "bad mixture uniform");
        rejects([&] { (void)source.sample(.5, invalid, .5, 0); }, "bad energy uniform");
        rejects([&] { (void)source.sample(.5, .5, invalid, 0); }, "bad angle uniform");
    }
    rejects([&] { (void)source.sample(.5, .5, .5, 1.1); }, "eta out of range");
    std::mt19937_64 rng(20261006);
    std::uniform_real_distribution<double> uniform(0, 1);
    constexpr int events = 80000;
    const double exact_mean = .25 * 2.5 + .75 * 4.5;
    for (double eta : {0.0, .5, 1.0}) {
        double w = 0, we = 0, w2 = 0, residual2 = 0;
        for (int event = 0; event < events; ++event) {
            const auto s = source.sample(uniform(rng), uniform(rng), uniform(rng), eta);
            w += s.weight; we += s.weight * s.enu_mev; w2 += s.weight * s.weight;
            residual2 += s.weight * s.weight * (s.enu_mev - exact_mean) * (s.enu_mev - exact_mean);
        }
        near(w / events, 1, 6 * std::sqrt(std::max(0.0, w2 / events - 1) / events) + 1e-12,
             "importance mean weight");
        near(we / w, exact_mean, 6 * std::sqrt(residual2) / w, "importance and analog recover same continuous target mean");
    }
    for (const char* defect : {"normalization", "cdf", "endpoint", "nodes", "axis", "energy-flow", "mass", "manifest", "invalid-json", "frame", "mixture", "marginal"}) {
        const auto path = tmp.path / (std::string(defect) + ".root"); fixture(path, defect);
        rejects([&] { const tao::IBDSourceSampler invalid(path.string()); }, defect);
    }
    const double me = G4Electron::Definition()->GetPDGMass() / MeV;
    const double mp = G4Proton::Definition()->GetPDGMass() / MeV;
    const double mn = G4Neutron::Definition()->GetPDGMass() / MeV;
    const double threshold = ((mn + me) * (mn + me) - mp * mp) / (2 * mp);
    rejects([&] { (void)tao::IBDSourceSampler::kinematics(threshold - .001, 0); }, "below-threshold physical root");
    for (double e : {1.8062, 1.807, 2.0, 4.0, 8.0, 14.347156575589979})
        for (int j = 0; j <= 128; ++j) closure(tao::IBDSourceSampler::kinematics(e, -1 + 2.0 * j / 128));
    std::cout << "synthetic: contract rejection, continuous CDF, file ownership, importance means, and lab closure passed\n";
}
void physical_source_tests(const std::string& path) {
    const tao::IBDSourceSampler source(path);
    for (int i = 0; i < 300; ++i) {
        const double u = (i + .5) / 300;
        for (double eta : {0.0, .5, 1.0}) {
            const auto s = source.sample(.25, u, std::fmod(u * 17, 1.0), eta);
            closure(s);
            near(source.angle_cdf(s.enu_mev, s.cosine_lab), std::fmod(u * 17, 1.0), 1e-12,
                 "physical angular inverse CDF");
            const double p = source.energy_density(s.enu_mev);
            near(s.weight, eta == 0 ? 1 : p / ((1 - eta) * p + eta / (source.energy_max() - source.energy_min())),
                 1e-13, "physical source p/q");
        }
    }
    check(source.manifest().find("\"total_sigma_multiplications\":1") != std::string::npos,
          "total sigma must be included exactly once and disclosed");
    std::cout << "physical source: mass/axes/target marginals, p/q, angular inverse and momentum closure passed\n";
}
void convergence(const std::string& coarse_path, const std::string& fine_path) {
    const tao::IBDSourceSampler coarse(coarse_path), fine(fine_path);
    double cdf_max = 0, mean_coarse = 0, mean_fine = 0;
    for (int i = 0; i < 4096; ++i) {
        const double u = (i + .5) / 4096;
        mean_coarse += coarse.sample(.9, u, .5, 0).enu_mev / 4096;
        mean_fine += fine.sample(.9, u, .5, 0).enu_mev / 4096;
        const double e = std::lerp(coarse.energy_min(), coarse.energy_max(), u);
        for (double c : {-.97, -.45, .03, .57, .99})
            cdf_max = std::max(cdf_max, std::abs(coarse.angle_cdf(e, c) - fine.angle_cdf(e, c)));
    }
    near(mean_coarse, mean_fine, 2e-5, "doubled energy grid source mean convergence");
    check(cdf_max < 2e-4, "doubled angular grid CDF convergence");
    std::unique_ptr<TFile> a(TFile::Open(coarse_path.c_str(), "READ")), b(TFile::Open(fine_path.c_str(), "READ"));
    double prompt_l1 = 0, intrinsic_l1 = 0, joint_l1 = 0;
    auto* ap = a->Get<TH1D>("TargetPrompt"); auto* bp = b->Get<TH1D>("TargetPrompt");
    auto* ai = a->Get<TH1D>("TargetIntrinsic"); auto* bi = b->Get<TH1D>("TargetIntrinsic");
    auto* aj = a->Get<TH2D>("TargetJoint"); auto* bj = b->Get<TH2D>("TargetJoint");
    for (int i = 0; i <= 2401; ++i) {
        prompt_l1 += std::abs(ap->GetBinContent(i) - bp->GetBinContent(i));
        intrinsic_l1 += std::abs(ai->GetBinContent(i) - bi->GetBinContent(i));
        for (int j = 0; j <= 2401; ++j) joint_l1 += std::abs(aj->GetBinContent(i, j) - bj->GetBinContent(i, j));
    }
    std::cout << std::setprecision(12) << "refinement: angle CDF max=" << cdf_max << " energy mean delta=" << std::abs(mean_coarse - mean_fine)
              << " prompt L1=" << prompt_l1 << " intrinsic L1=" << intrinsic_l1 << " joint L1=" << joint_l1 << '\n';
    check(prompt_l1 < 3e-4 && intrinsic_l1 < 1e-5 && joint_l1 < 5e-4,
          "theoretical targets must converge under grid/quadrature doubling");
}
} // namespace
int main(int argc, char** argv) {
    try {
        synthetic_tests();
        if (argc > 1) physical_source_tests(argv[1]);
        for (int i = 2; i < argc; ++i) convergence(argv[i - 1], argv[i]);
        std::cout << "test_source_sampler passed\n"; return 0;
    } catch (const std::exception& e) { std::cerr << "test_source_sampler: " << e.what() << '\n'; return 1; }
}
