#include "tao/Coincidence.h++"
#include "tao/CoincidenceMatrices.h++"

#include <TFile.h>
#include <TObjString.h>
#include <TTree.h>

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace tao {
namespace {
std::string quote(const std::string& text) {
    std::ostringstream out;
    out << '"';
    for(const auto ch:text) {
        if(ch=='"' || ch=='\\') out << '\\';
        if(ch=='\n') out << "\\n";
        else if(ch=='\r') out << "\\r";
        else if(ch=='\t') out << "\\t";
        else if(static_cast<unsigned char>(ch)<32) throw std::invalid_argument("control character in metadata");
        else out << ch;
    }
    out << '"';
    return out.str();
}
}
struct CoincidenceOutput::Impl {
    CoincidenceConfig config;
    std::unique_ptr<TFile> file;
    TTree* events{};
    TTree* captures{};
    CoincidenceEvent event;
    CaptureRecord capture;
    std::unique_ptr<CoincidenceMatrices> matrices;
    bool finished{};
    explicit Impl(const CoincidenceConfig& c):config(c) {
        const auto path=std::filesystem::path(c.source.output);
        if(std::filesystem::exists(path)) throw std::runtime_error("refusing existing pilot output: "+path.string());
        if(!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
        file=std::make_unique<TFile>(path.c_str(),"CREATE");
        if(file->IsZombie()) throw std::runtime_error("cannot exclusively create pilot ROOT");
        if(c.production_matrices) { matrices=std::make_unique<CoincidenceMatrices>(); return; }
        events=new TTree("Events","Every generated IBD; truth-assisted cuts, no muon veto");
        events->SetDirectory(file.get());
#define EVENT_BRANCH(name) events->Branch(#name,&event.name)
        EVENT_BRANCH(EventID); EVENT_BRANCH(Weight); EVENT_BRANCH(X); EVENT_BRANCH(Enu); EVENT_BRANCH(TkinN);
        EVENT_BRANCH(Radius); EVENT_BRANCH(VertexX); EVENT_BRANCH(VertexY); EVENT_BRANCH(VertexZ);
        EVENT_BRANCH(PromptDepositLS); EVENT_BRANCH(PromptEMDepositLS); EVENT_BRANCH(PromptRecoilDepositLS);
        EVENT_BRANCH(LateDepositLS); EVENT_BRANCH(DelayedDepositLS); EVENT_BRANCH(DelayedEMDepositLS); EVENT_BRANCH(DelayedRecoilDepositLS);
        EVENT_BRANCH(CaptureTimeNS); EVENT_BRANCH(CaptureX); EVENT_BRANCH(CaptureY); EVENT_BRANCH(CaptureZ); EVENT_BRANCH(DeltaRMM);
        EVENT_BRANCH(DelayedCentroidX); EVENT_BRANCH(DelayedCentroidY); EVENT_BRANCH(DelayedCentroidZ);
        EVENT_BRANCH(ExpectedCaptureQMeV); EVENT_BRANCH(ObservedCaptureTransferMeV); EVENT_BRANCH(RetainedExcitationMeV);
        EVENT_BRANCH(CaptureModelResidualMeV); EVENT_BRANCH(TransportResidualMeV); EVENT_BRANCH(PhysicalEnergyResidualMeV);
        EVENT_BRANCH(AllDepositLS); EVENT_BRANCH(DepositOutside); EVENT_BRANCH(EscapeAvailable); EVENT_BRANCH(HorizonAvailable);
        EVENT_BRANCH(ClampRemovedMeV); EVENT_BRANCH(MaxCaptureModelResidualMeV); EVENT_BRANCH(MaxStepTransportResidualMeV);
        EVENT_BRANCH(CaptureCount); EVENT_BRANCH(CaptureZTarget); EVENT_BRANCH(CaptureATarget); EVENT_BRANCH(Status);
        EVENT_BRANCH(HasCapture); EVENT_BRANCH(InFV650); EVENT_BRANCH(InFV800);
        EVENT_BRANCH(PassTime); EVENT_BRANCH(PassDistance); EVENT_BRANCH(PassEnergy); EVENT_BRANCH(PassAll);
#undef EVENT_BRANCH
        captures=new TTree("Captures","Capture-family truth, independent nuclear Q and raw model transfer");
        captures->SetDirectory(file.get());
#define CAPTURE_BRANCH(name) captures->Branch(#name,&capture.name)
        CAPTURE_BRANCH(EventID); CAPTURE_BRANCH(FamilyID); CAPTURE_BRANCH(TargetZ); CAPTURE_BRANCH(TargetA);
        CAPTURE_BRANCH(ResidualZ); CAPTURE_BRANCH(ResidualA); CAPTURE_BRANCH(TimeNS); CAPTURE_BRANCH(XMM); CAPTURE_BRANCH(YMM); CAPTURE_BRANCH(ZMM);
        CAPTURE_BRANCH(ExpectedQMeV); CAPTURE_BRANCH(ObservedTransferMeV); CAPTURE_BRANCH(RetainedExcitationMeV); CAPTURE_BRANCH(ModelResidualMeV);
        CAPTURE_BRANCH(DepositLSMeV); CAPTURE_BRANCH(EMDepositLSMeV); CAPTURE_BRANCH(RecoilDepositLSMeV); CAPTURE_BRANCH(DepositOutsideMeV);
        CAPTURE_BRANCH(InLS); CAPTURE_BRANCH(IndependentQValid);
#undef CAPTURE_BRANCH
    }
};
CoincidenceOutput::CoincidenceOutput(const CoincidenceConfig& config):impl_(std::make_unique<Impl>(config)) {}
CoincidenceOutput::~CoincidenceOutput() = default;
void CoincidenceOutput::event(const CoincidenceEvent& event,const std::vector<CaptureRecord>& captures) {
    if(impl_->matrices) { impl_->matrices->add(event); return; }
    impl_->event=event;
    if(impl_->events->Fill()<0) throw std::runtime_error("pilot Events write failed");
    for(const auto& capture:captures) {
        impl_->capture=capture;
        if(impl_->captures->Fill()<0) throw std::runtime_error("pilot Captures write failed");
    }
}
void CoincidenceOutput::finish(const CoincidenceDiagnostics& d,double seconds,const std::string& source_manifest) {
    if(impl_->finished) throw std::logic_error("pilot output already finished");
    const auto& c=impl_->config;
    const bool valid=d.invalid_events==0 && d.transport_violations==0 && d.capture_model_violations==0
        && d.neutron_processes_verified && d.generated_events==c.source.events;
    std::ostringstream m;
    m << std::setprecision(17)
      << "{\"schema\":" << quote(c.production_matrices?"tao-coincidence-matrices-v1":"tao-coincidence-pilot-v1")
      << ",\"generated_events\":" << d.generated_events
      << ",\"seed\":" << c.source.seed << ",\"job_id\":" << quote(c.source.job_id)
      << ",\"transport_seconds\":" << seconds
      << ",\"official_selection_stage\":\"unknown\",\"source_manifest\":" << source_manifest
      << ",\"configuration\":{\"source_table\":" << quote(c.source.source_table)
      << (c.production_matrices?",\"production_matrices\":true":"")
      << ",\"ls_composition\":" << quote(c.source.ls_composition)
      << ",\"density_g_cm3\":" << c.source.ls_density_g_cm3
      << ",\"material_temperature_kelvin\":" << d.material_temperature_kelvin
      << ",\"gd_mass_fraction\":" << c.source.gd_mass_fraction
      << ",\"ls_element_mass_fractions\":{";
    bool first=true;
    for(const auto& f:ls_element_fractions(c.source)) {
        if(!first) m << ',';
        first=false;
        m << quote(f.symbol) << ':' << f.mass_fraction;
    }
    m << "},\"neutrino_source\":\"cylinder\",\"core_center_mm\":[-43200,0,0],\"core_radius_mm\":1850,\"core_height_mm\":4200"
      << ",\"ls_radius_mm\":900,\"source_radius_mm\":800,\"world_radius_mm\":1200"
      << ",\"proposal_flat_fraction\":" << c.source.proposal_flat_fraction
      << ",\"prompt_window_ns\":" << c.source.prompt_window_ns
      << ",\"transport_horizon_ns\":" << c.transport_horizon_ns
      << ",\"capture_model\":\"G4NeutronRadCaptureHP 0..20 MeV\",\"neutron_physics\":\"HP elastic + radiative capture only; no inelastic/fission\""
      << ",\"delayed_observable\":\"capture-family LS deposited energy; no gamma calibration or reconstructed vertex\""
      << ",\"prompt_observable\":\"non-capture LS deposit within prompt gate; crossing-step convention\""
      << ",\"energy_accounting\":\"independent nuclear mass Q versus observed capture transfer; residual excitation retained, no decay physics\"}"
      << ",\"cuts\":{\"time_min_ns\":" << c.time_min_ns << ",\"time_max_ns\":" << c.time_max_ns
      << ",\"distance_max_mm\":" << c.distance_max_mm << ",\"delayed_min_mev\":" << c.delayed_min_mev
      << ",\"delayed_max_mev\":" << c.delayed_max_mev
      << ",\"prompt_radius_max_mm\":800,\"boundaries\":\"strict\",\"muon_veto\":false"
      << ",\"observables\":\"truth-assisted; delayed LS deposited-energy proxy\"}"
      << ",\"status_codes\":{\"0\":\"single LS capture\",\"1\":\"no capture\",\"2\":\"outside LS capture\",\"3\":\"multiple captures\",\"4\":\"unknown nuclear Q\"}"
      << ",\"diagnostics\":{\"scientific_valid\":" << (valid?"true":"false")
      << ",\"invalid_events\":" << d.invalid_events << ",\"transport_violations\":" << d.transport_violations
      << ",\"capture_model_violations\":" << d.capture_model_violations << ",\"captures\":" << d.captures
      << ",\"missing_captures\":" << d.missing_captures << ",\"multiple_captures\":" << d.multiple_captures
      << ",\"clamped_steps\":" << d.clamped_steps << ",\"clamp_removed_mev\":" << d.clamp_removed_mev
      << ",\"max_abs_transport_residual_mev\":" << d.max_abs_transport_residual_mev
      << ",\"max_abs_capture_model_residual_mev\":" << d.max_abs_capture_model_residual_mev
      << ",\"max_abs_physical_residual_mev\":" << d.max_abs_physical_residual_mev
      << ",\"spatial_attempts\":" << d.spatial_attempts << ",\"spatial_rejections\":" << d.spatial_rejections
      << ",\"neutron_processes_verified\":" << (d.neutron_processes_verified?"true":"false") << "}";
    if(c.production_matrices) {
        m << ",\"production_matrices\":true,\"matrix_contract\":\"Selected=PassAll; X/Y flows retained; selected row denominator=sum selected W including all Y flows\"";
        impl_->matrices->write(*impl_->file);
    }
    m << "}";
    impl_->file->cd();
    auto* metadata=impl_->file->mkdir("Metadata");
    if(!metadata || !metadata->cd()) throw std::runtime_error("cannot create pilot metadata directory");
    TObjString manifest(m.str().c_str());
    if(manifest.Write("manifest")<=0) throw std::runtime_error("pilot manifest persistence failed");
    impl_->file->cd();
    const auto written=impl_->file->Write();
    // Production histograms are detached and explicitly persisted above; the
    // directory has no live objects left to write, so ROOT may return zero.
    if(written<0 || (!c.production_matrices && written==0)
       || impl_->file->TestBit(TFile::kWriteError))
        throw std::runtime_error("pilot ROOT persistence failed");
    impl_->file->Flush();
    if(impl_->file->TestBit(TFile::kWriteError)) throw std::runtime_error("pilot ROOT flush failed");
    impl_->file->Close();
    if(impl_->file->TestBit(TFile::kWriteError)) throw std::runtime_error("pilot ROOT close failed");
    impl_->finished=true;
}
} // namespace tao
