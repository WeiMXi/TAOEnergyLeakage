#pragma once

#include "tao/Config.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tao {
class IBDSourceSampler;

struct CoincidenceConfig {
    Config source;
    bool production_matrices = false;
    double transport_horizon_ns = 200000;
    double time_min_ns = 2000, time_max_ns = 100000;
    double distance_max_mm = 500;
    double delayed_min_mev = 4, delayed_max_mev = 10;
};

// Truth-assisted observables, not reconstructed TAO candidates. Every generated
// event is written, including missing captures and all failed cuts.
struct CoincidenceEvent {
    std::uint64_t EventID{};
    double Weight = 1, X{}, Enu{}, TkinN{}, Radius{}, VertexX{}, VertexY{}, VertexZ{};
    double PromptDepositLS{}, PromptEMDepositLS{}, PromptRecoilDepositLS{};
    double LateDepositLS{}, DelayedDepositLS{}, DelayedEMDepositLS{}, DelayedRecoilDepositLS{};
    double CaptureTimeNS{}, CaptureX{}, CaptureY{}, CaptureZ{}, DeltaRMM{};
    double DelayedCentroidX{}, DelayedCentroidY{}, DelayedCentroidZ{};
    double ExpectedCaptureQMeV{}, ObservedCaptureTransferMeV{}, RetainedExcitationMeV{};
    double CaptureModelResidualMeV{}, TransportResidualMeV{}, PhysicalEnergyResidualMeV{};
    double AllDepositLS{}, DepositOutside{}, EscapeAvailable{}, HorizonAvailable{};
    double ClampRemovedMeV{}, MaxCaptureModelResidualMeV{}, MaxStepTransportResidualMeV{};
    int CaptureCount{}, CaptureZTarget{}, CaptureATarget{}, Status{};
    bool HasCapture{}, InFV650{}, InFV800{}, PassTime{}, PassDistance{}, PassEnergy{}, PassAll{};
};

struct CaptureRecord {
    std::uint64_t EventID{};
    int FamilyID{}, TargetZ{}, TargetA{}, ResidualA{}, ResidualZ{};
    double TimeNS{}, XMM{}, YMM{}, ZMM{};
    double ExpectedQMeV{}, ObservedTransferMeV{}, RetainedExcitationMeV{}, ModelResidualMeV{};
    double DepositLSMeV{}, EMDepositLSMeV{}, RecoilDepositLSMeV{}, DepositOutsideMeV{};
    bool InLS{}, IndependentQValid{};
};

struct CoincidenceDiagnostics {
    std::uint64_t generated_events{}, invalid_events{}, transport_violations{}, capture_model_violations{};
    std::uint64_t captures{}, missing_captures{}, multiple_captures{}, clamped_steps{};
    std::uint64_t spatial_attempts{}, spatial_rejections{};
    double max_abs_transport_residual_mev{}, max_abs_capture_model_residual_mev{};
    double max_abs_physical_residual_mev{}, clamp_removed_mev{}, material_temperature_kelvin{};
    bool neutron_processes_verified{};
};

[[nodiscard]] CoincidenceConfig parse_coincidence_config(int argc, char** argv);
[[nodiscard]] std::string coincidence_usage();
void evaluate_coincidence(CoincidenceEvent& event, const CoincidenceConfig& config);
[[nodiscard]] double expected_capture_q_mev(double target_nuclear_mass,
                                           double residual_nuclear_mass,
                                           double neutron_mass);

class CoincidenceOutput {
public:
    explicit CoincidenceOutput(const CoincidenceConfig& config);
    ~CoincidenceOutput();
    CoincidenceOutput(const CoincidenceOutput&) = delete;
    CoincidenceOutput& operator=(const CoincidenceOutput&) = delete;
    void event(const CoincidenceEvent& event, const std::vector<CaptureRecord>& captures);
    void finish(const CoincidenceDiagnostics& diagnostics, double seconds,
                const std::string& source_manifest);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void simulate_coincidence(const CoincidenceConfig& config, const IBDSourceSampler& source,
                          CoincidenceOutput& output, CoincidenceDiagnostics& diagnostics);
} // namespace tao
