#include "tao/Coincidence.hpp"
#include "tao/IBDSourceSampler.hpp"
#include "tao/ReactorSource.hpp"

#include <G4DynamicParticle.hh>
#include <G4Electron.hh>
#include <G4EmStandardPhysics_option4.hh>
#include <G4Event.hh>
#include <G4Gamma.hh>
#include <G4HadronElasticPhysicsHP.hh>
#include <G4HadronicProcess.hh>
#include <G4IonTable.hh>
#include <G4LogicalVolume.hh>
#include <G4Material.hh>
#include <G4Neutron.hh>
#include <G4NeutronCaptureProcess.hh>
#include <G4NeutronHPCaptureXS.hh>
#include <G4NeutronRadCaptureHP.hh>
#include <G4NistManager.hh>
#include <G4NucleiProperties.hh>
#include <G4Nucleus.hh>
#include <G4Orb.hh>
#include <G4PhysicalConstants.hh>
#include <G4Positron.hh>
#include <G4PrimaryParticle.hh>
#include <G4PrimaryVertex.hh>
#include <G4ProcessManager.hh>
#include <G4ProcessVector.hh>
#include <G4PVPlacement.hh>
#include <G4RunManager.hh>
#include <G4Step.hh>
#include <G4StepLimiterPhysics.hh>
#include <G4SystemOfUnits.hh>
#include <G4Track.hh>
#include <G4TrackingManager.hh>
#include <G4UserEventAction.hh>
#include <G4UserLimits.hh>
#include <G4UserRunAction.hh>
#include <G4UserSteppingAction.hh>
#include <G4UserTrackingAction.hh>
#include <G4VModularPhysicsList.hh>
#include <G4VPhysicsConstructor.hh>
#include <G4VUserDetectorConstruction.hh>
#include <G4VUserEventInformation.hh>
#include <G4VUserPrimaryGeneratorAction.hh>
#include <G4VUserTrackInformation.hh>
#include <G4HadronicProcessType.hh>
#include <Randomize.hh>
#include <CLHEP/Random/RanecuEngine.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace tao {
namespace {
class CapturePhysics final: public G4VPhysicsConstructor {
public:
    CapturePhysics():G4VPhysicsConstructor("CaptureOnly") {}
    void ConstructParticle() override { G4Neutron::Definition(); }
    void ConstructProcess() override {
        auto process=std::make_unique<G4NeutronCaptureProcess>();
        auto model=std::make_unique<G4NeutronRadCaptureHP>();
        model->SetMinEnergy(0); model->SetMaxEnergy(20*MeV);
        process->RegisterMe(model.release());
        process->AddDataSet(std::make_unique<G4NeutronHPCaptureXS>().release());
        G4Neutron::Definition()->GetProcessManager()->AddDiscreteProcess(process.release());
    }
};
class CoincidencePhysics final: public G4VModularPhysicsList {
public:
    explicit CoincidencePhysics(const CoincidenceConfig& c) {
        SetVerboseLevel(0); defaultCutValue=c.source.cut_mm*mm;
        RegisterPhysics(std::make_unique<G4EmStandardPhysics_option4>(0).release());
        RegisterPhysics(std::make_unique<G4HadronElasticPhysicsHP>(0).release());
        RegisterPhysics(std::make_unique<CapturePhysics>().release());
        auto limiter=std::make_unique<G4StepLimiterPhysics>();
        limiter->SetApplyToAll(false);
        RegisterPhysics(limiter.release());
    }
    void SetCuts() override { SetCutsWithDefault(); }
};
class CoincidenceDetector final: public G4VUserDetectorConstruction {
public:
    CoincidenceDetector(const CoincidenceConfig& c,CoincidenceDiagnostics& d)
        :c_(c),d_(d),limits_(std::make_unique<G4UserLimits>(c.source.max_step_mm*mm)) {}
    G4VPhysicalVolume* Construct() override {
        auto* nist=G4NistManager::Instance();
        const auto fractions=ls_element_fractions(c_.source);
        auto material=std::make_unique<G4Material>("GdLS",c_.source.ls_density_g_cm3*g/cm3,
                                                  static_cast<G4int>(fractions.size()), kStateLiquid, 223.15 * kelvin);
        for(const auto& f:fractions) material->AddElement(nist->FindOrBuildElement(f.symbol),f.mass_fraction);
        d_.material_temperature_kelvin=material->GetTemperature()/kelvin;
        auto* ls_material=material.release();
        auto world_solid=std::make_unique<G4Orb>("World",c_.source.world_radius_mm*mm);
        auto world_lv=std::make_unique<G4LogicalVolume>(world_solid.release(),nist->FindOrBuildMaterial("G4_Galactic"),"World");
        auto* world=world_lv.release();
        auto placement=std::make_unique<G4PVPlacement>(nullptr,G4ThreeVector{},world,"World",nullptr,false,0,true);
        auto ls_solid=std::make_unique<G4Orb>("GdLS",c_.source.ls_radius_mm*mm);
        auto ls_lv=std::make_unique<G4LogicalVolume>(ls_solid.release(),ls_material,"GdLS");
        ls_=ls_lv.release(); ls_->SetUserLimits(limits_.get());
        auto inner=std::make_unique<G4PVPlacement>(nullptr,G4ThreeVector{},ls_,"GdLS",world,false,0,true);
        inner.release();
        return placement.release();
    }
    [[nodiscard]] const G4LogicalVolume* ls() const noexcept { return ls_; }
private:
    const CoincidenceConfig& c_;
    CoincidenceDiagnostics& d_;
    std::unique_ptr<G4UserLimits> limits_;
    G4LogicalVolume* ls_{};
};
class CoincidenceTruth final: public G4VUserEventInformation {
public:
    explicit CoincidenceTruth(CoincidenceEvent value):event(value) {}
    void Print() const override {}
    CoincidenceEvent event;
};
class CoincidenceGenerator final: public G4VUserPrimaryGeneratorAction {
public:
    CoincidenceGenerator(const CoincidenceConfig& c,const IBDSourceSampler& source,CoincidenceDiagnostics& d)
        :c_(c),source_(source),d_(d),reactor_(ReactorSourceConfig{"cylinder",c.source.beam_direction,
          c.source.reactor_center_mm,c.source.core_axis,c.source.core_radius_mm,c.source.core_height_mm,c.source.source_radius_mm}) {}
    void GeneratePrimaries(G4Event* event) override {
        const auto mix=G4UniformRand(),energy=G4UniformRand(),angle=G4UniformRand();
        const auto sample=source_.sample(mix,energy,angle,c_.source.proposal_flat_fraction);
        const auto geometry=reactor_.sample([]{return G4UniformRand();});
        d_.spatial_attempts+=geometry.attempts; d_.spatial_rejections+=geometry.attempts-1;
        const G4ThreeVector nu{geometry.neutrino_direction.x,geometry.neutrino_direction.y,geometry.neutrino_direction.z};
        const G4ThreeVector pos{geometry.vertex_mm.x*mm,geometry.vertex_mm.y*mm,geometry.vertex_mm.z*mm};
        const auto basis1=nu.orthogonal().unit(),basis2=nu.cross(basis1).unit();
        const auto phi=twopi*G4UniformRand();
        const auto sine=std::sqrt(std::max(0.0,1-sample.cosine_lab*sample.cosine_lab));
        const auto direction=sample.cosine_lab*nu+sine*(std::cos(phi)*basis1+std::sin(phi)*basis2);
        const auto pe=sample.positron_momentum_mev*MeV*direction;
        const auto pn=sample.enu_mev*MeV*nu-pe;
        if(std::abs(pn.mag()/MeV-sample.neutron_momentum_mev)>1e-8)
            throw std::runtime_error("source momentum closure failure");
        auto vertex=std::make_unique<G4PrimaryVertex>(pos,0);
        auto positron=std::make_unique<G4PrimaryParticle>(G4Positron::Definition(),pe.x(),pe.y(),pe.z());
        auto neutron=std::make_unique<G4PrimaryParticle>(G4Neutron::Definition(),pn.x(),pn.y(),pn.z());
        vertex->SetPrimary(positron.release()); vertex->SetPrimary(neutron.release());
        event->AddPrimaryVertex(vertex.release());
        CoincidenceEvent truth;
        truth.EventID=static_cast<std::uint64_t>(event->GetEventID());
        truth.Weight=sample.weight; truth.X=sample.positron_kinetic_mev+2*electron_mass_c2/MeV;
        truth.Enu=sample.enu_mev; truth.TkinN=sample.neutron_kinetic_mev; truth.Radius=pos.mag()/mm;
        truth.VertexX=geometry.vertex_mm.x; truth.VertexY=geometry.vertex_mm.y; truth.VertexZ=geometry.vertex_mm.z;
        event->SetUserInformation(std::make_unique<CoincidenceTruth>(truth).release());
    }
private:
    const CoincidenceConfig& c_;
    const IBDSourceSampler& source_;
    CoincidenceDiagnostics& d_;
    ReactorSource reactor_;
};
class Family final: public G4VUserTrackInformation {
public:
    explicit Family(int value=0):id(value) {}
    void Print() const override {}
    int id{};
};
int family(const G4Track& track) {
    const auto* info=dynamic_cast<const Family*>(track.GetUserInformation());
    return info?info->id:0;
}
void set_family(G4Track& track,int id) {
    if(auto* info=dynamic_cast<Family*>(track.GetUserInformation())) info->id=id;
    else track.SetUserInformation(std::make_unique<Family>(id).release());
}
bool em_particle(const G4ParticleDefinition& p) {
    return &p==G4Electron::Definition() || &p==G4Positron::Definition() || &p==G4Gamma::Definition();
}
double available(const G4ParticleDefinition& p,double kinetic,double total) {
    if(&p==G4Gamma::Definition()) return total;
    if(&p==G4Positron::Definition()) return kinetic+2*electron_mass_c2/MeV;
    if(&p==G4Electron::Definition() || &p==G4Neutron::Definition()
       || p.GetParticleType()=="nucleus" || p.GetParticleName()=="proton") return kinetic;
    throw std::runtime_error("unexpected particle: "+p.GetParticleName());
}
double available(const G4Track& t) {
    return available(*t.GetDefinition(),t.GetKineticEnergy()/MeV,t.GetTotalEnergy()/MeV);
}
double available(const G4ParticleDefinition& p,const G4StepPoint& s) {
    return available(p,s.GetKineticEnergy()/MeV,s.GetTotalEnergy()/MeV);
}
class CoincidenceEventAction final: public G4UserEventAction {
public:
    CoincidenceEventAction(const CoincidenceConfig& c,CoincidenceOutput& o,CoincidenceDiagnostics& d):c_(c),o_(o),d_(d) {}
    void BeginOfEventAction(const G4Event* event) override {
        const auto* truth=dynamic_cast<const CoincidenceTruth*>(event->GetUserInformation());
        if(!truth) throw std::runtime_error("missing source truth");
        data=truth->event; captures.clear(); centroid=G4ThreeVector{};
    }
    void EndOfEventAction(const G4Event*) override {
        data.CaptureCount=static_cast<int>(captures.size());
        data.Status=captures.empty()?1:3;
        if(captures.size()==1) {
            const auto& capture=captures.front();
            data.Status=capture.IndependentQValid?(capture.InLS?0:2):4;
            data.CaptureTimeNS=capture.TimeNS; data.CaptureX=capture.XMM;
            data.CaptureY=capture.YMM; data.CaptureZ=capture.ZMM;
            data.CaptureZTarget=capture.TargetZ; data.CaptureATarget=capture.TargetA;
            const auto dx=data.CaptureX-data.VertexX,dy=data.CaptureY-data.VertexY,dz=data.CaptureZ-data.VertexZ;
            data.DeltaRMM=std::sqrt(dx*dx+dy*dy+dz*dz);
        }
        if(data.DelayedDepositLS>0) {
            data.DelayedCentroidX=centroid.x()/data.DelayedDepositLS;
            data.DelayedCentroidY=centroid.y()/data.DelayedDepositLS;
            data.DelayedCentroidZ=centroid.z()/data.DelayedDepositLS;
        }
        const auto sinks=data.AllDepositLS+data.DepositOutside+data.EscapeAvailable+data.HorizonAvailable+data.RetainedExcitationMeV;
        data.TransportResidualMeV=data.X+data.TkinN+data.ObservedCaptureTransferMeV-sinks;
        data.PhysicalEnergyResidualMeV=data.X+data.TkinN+data.ExpectedCaptureQMeV-sinks;
        evaluate_coincidence(data,c_);
        ++d_.generated_events;
        d_.captures+=captures.size();
        if(captures.empty()) ++d_.missing_captures;
        if(captures.size()>1) ++d_.multiple_captures;
        if(data.Status==4 || !std::isfinite(data.TransportResidualMeV)
           || !std::isfinite(data.CaptureModelResidualMeV) || !std::isfinite(data.PhysicalEnergyResidualMeV)) ++d_.invalid_events;
        if(std::abs(data.TransportResidualMeV)>energy_tolerance_mev
           || std::abs(data.PhysicalEnergyResidualMeV)>energy_tolerance_mev
           || data.MaxStepTransportResidualMeV>energy_tolerance_mev) ++d_.transport_violations;
        if(data.MaxCaptureModelResidualMeV>energy_tolerance_mev || data.Status==4) ++d_.capture_model_violations;
        d_.max_abs_transport_residual_mev=std::max(d_.max_abs_transport_residual_mev,std::abs(data.TransportResidualMeV));
        d_.max_abs_capture_model_residual_mev=std::max(d_.max_abs_capture_model_residual_mev,data.MaxCaptureModelResidualMeV);
        d_.max_abs_physical_residual_mev=std::max(d_.max_abs_physical_residual_mev,std::abs(data.PhysicalEnergyResidualMeV));
        o_.event(data,captures);
    }
    CoincidenceEvent data;
    std::vector<CaptureRecord> captures;
    G4ThreeVector centroid;
private:
    const CoincidenceConfig& c_;
    CoincidenceOutput& o_;
    CoincidenceDiagnostics& d_;
};
class CoincidenceTracking final: public G4UserTrackingAction {
public:
    void PreUserTrackingAction(const G4Track* track) override {
        if(!track->GetUserInformation()) set_family(*const_cast<G4Track*>(track),0);
    }
    void PostUserTrackingAction(const G4Track* track) override {
        const auto id=family(*track);
        for(auto* secondary:*fpTrackingManager->GimmeSecondaries())
            if(!secondary->GetUserInformation()) set_family(*const_cast<G4Track*>(secondary),id);
    }
};
class CoincidenceStepping final: public G4UserSteppingAction {
public:
    CoincidenceStepping(const CoincidenceConfig& c,const CoincidenceDetector& detector,CoincidenceEventAction& events,CoincidenceDiagnostics& d)
        :c_(c),detector_(detector),events_(events),d_(d) {}
    void UserSteppingAction(const G4Step* step) override {
        auto* track=step->GetTrack();
        const auto* pre=step->GetPreStepPoint(); const auto* post=step->GetPostStepPoint();
        const auto* process=post->GetProcessDefinedStep();
        const bool capture=track->GetDefinition()==G4Neutron::Definition() && process && process->GetProcessSubType()==fCapture;
        auto& e=events_.data;
        auto id=family(*track);
        const auto raw=step->GetTotalEnergyDeposit()/MeV;
        const auto initial=available(*track->GetDefinition(),*pre);
        double secondaries=0,excitation=0;
        for(const auto* secondary:*step->GetSecondaryInCurrentStep()) {
            secondaries+=available(*secondary);
            const auto* definition=secondary->GetDefinition();
            if(definition->GetParticleType()=="nucleus") {
                const int z=definition->GetAtomicNumber(),a=definition->GetAtomicMass();
                if(z>0 && a>=z) excitation+=std::max(0.0,definition->GetPDGMass()/MeV-G4NucleiProperties::GetNuclearMass(a,z)/MeV);
            }
        }
        const bool killed=track->GetTrackStatus()==fStopAndKill || track->GetTrackStatus()==fKillTrackAndSecondaries;
        const auto remaining=(post->GetStepStatus()==fWorldBoundary || !killed)
            ?available(*track->GetDefinition(),*post):0;
        double booked=raw;
        if(capture) {
            CaptureRecord r;
            r.EventID=e.EventID; r.FamilyID=static_cast<int>(events_.captures.size())+1;
            r.TimeNS=post->GetGlobalTime()/ns;
            r.XMM=post->GetPosition().x()/mm; r.YMM=post->GetPosition().y()/mm; r.ZMM=post->GetPosition().z()/mm;
            r.InLS=pre->GetPhysicalVolume() && pre->GetPhysicalVolume()->GetLogicalVolume()==detector_.ls();
            const auto* hadronic=dynamic_cast<const G4HadronicProcess*>(process);
            const auto* nucleus=hadronic?hadronic->GetTargetNucleus():nullptr;
            if(nucleus) {
                r.TargetZ=nucleus->GetZ_asInt(); r.TargetA=nucleus->GetA_asInt();
                r.ResidualZ=r.TargetZ; r.ResidualA=r.TargetA+1;
                try {
                    r.ExpectedQMeV=expected_capture_q_mev(G4NucleiProperties::GetNuclearMass(r.TargetA,r.TargetZ)/MeV,
                        G4NucleiProperties::GetNuclearMass(r.ResidualA,r.ResidualZ)/MeV,G4Neutron::Definition()->GetPDGMass()/MeV);
                    r.IndependentQValid=true;
                } catch(const std::exception&) {r.IndependentQValid=false;}
            }
            r.ObservedTransferMeV=raw+secondaries+remaining+excitation-initial;
            r.RetainedExcitationMeV=excitation;
            r.ModelResidualMeV=r.ExpectedQMeV-r.ObservedTransferMeV;
            e.ExpectedCaptureQMeV+=r.ExpectedQMeV; e.ObservedCaptureTransferMeV+=r.ObservedTransferMeV;
            e.RetainedExcitationMeV+=excitation; e.CaptureModelResidualMeV+=r.ModelResidualMeV;
            e.MaxCaptureModelResidualMeV=std::max(e.MaxCaptureModelResidualMeV,std::abs(r.ModelResidualMeV));
            events_.captures.push_back(r); id=r.FamilyID;
            for(auto* secondary:*step->GetSecondaryInCurrentStep()) set_family(*const_cast<G4Track*>(secondary),id);
        } else {
            booked=clamp_booked_edep_mev(raw,initial-secondaries);
            if(booked<raw) {++d_.clamped_steps;d_.clamp_removed_mev+=raw-booked;e.ClampRemovedMeV+=raw-booked;}
            const auto residual=initial-booked-secondaries-remaining;
            e.MaxStepTransportResidualMeV=std::max(e.MaxStepTransportResidualMeV,std::abs(residual));
            for(auto* secondary:*step->GetSecondaryInCurrentStep()) set_family(*const_cast<G4Track*>(secondary),id);
        }
        if(pre->GetGlobalTime()/ns>c_.transport_horizon_ns) {
            // Completed-step policy matches the declared transport approximation.
            // Secondaries account for themselves; this parent remainder is unique.
            e.HorizonAvailable+=booked+remaining;
            track->SetTrackStatus(fStopAndKill);
            return;
        }
        const bool in_ls=pre->GetPhysicalVolume() && pre->GetPhysicalVolume()->GetLogicalVolume()==detector_.ls();
        if(in_ls) e.AllDepositLS+=booked;
        else e.DepositOutside+=booked;
        if(id>0) {
            auto& r=events_.captures.at(static_cast<std::size_t>(id-1));
            if(in_ls) {
                r.DepositLSMeV+=booked; e.DelayedDepositLS+=booked;
                if(em_particle(*track->GetDefinition())) {r.EMDepositLSMeV+=booked;e.DelayedEMDepositLS+=booked;}
                else {r.RecoilDepositLSMeV+=booked;e.DelayedRecoilDepositLS+=booked;}
                const auto midpoint=(pre->GetPosition()+post->GetPosition())/(2*mm);
                events_.centroid+=booked*midpoint;
            } else r.DepositOutsideMeV+=booked;
        } else if(in_ls) {
            if(pre->GetGlobalTime()/ns<=c_.source.prompt_window_ns) {
                e.PromptDepositLS+=booked;
                if(em_particle(*track->GetDefinition())) e.PromptEMDepositLS+=booked;
                else e.PromptRecoilDepositLS+=booked;
            } else e.LateDepositLS+=booked;
        }
        if(post->GetStepStatus()==fWorldBoundary) {
            // Boundary energy is not zero even if G4 marks fStopAndKill.
            e.EscapeAvailable+=available(*track->GetDefinition(),*post);
        } else if(post->GetGlobalTime()/ns>c_.transport_horizon_ns) {
            e.HorizonAvailable+=remaining;
            track->SetTrackStatus(fStopAndKill);
        }
    }
private:
    const CoincidenceConfig& c_;
    const CoincidenceDetector& detector_;
    CoincidenceEventAction& events_;
    CoincidenceDiagnostics& d_;
};
class CoincidenceRunAction final: public G4UserRunAction {
public:
    explicit CoincidenceRunAction(CoincidenceDiagnostics& d):d_(d) {}
    void BeginOfRunAction(const G4Run*) override {
        int elastic=0,capture=0;
        const auto* processes=G4Neutron::Definition()->GetProcessManager()->GetProcessList();
        for(std::size_t i=0;i<processes->size();++i) {
            const auto* p=(*processes)[static_cast<G4int>(i)];
            if(p->GetProcessName()=="hadElastic") ++elastic;
            else if(p->GetProcessSubType()==fCapture) {
                ++capture;
                const auto* process=dynamic_cast<const G4HadronicProcess*>(p);
                if(!process) throw std::runtime_error("capture is not a hadronic process");
                const auto& models=const_cast<G4HadronicProcess*>(process)->GetHadronicInteractionList();
                if(models.size()!=1 || dynamic_cast<G4NeutronRadCaptureHP*>(models.front())==nullptr)
                    throw std::runtime_error("capture model differs from G4NeutronRadCaptureHP");
                const auto* store=const_cast<G4HadronicProcess*>(process)->GetCrossSectionDataStore();
                if(!store || store->GetDataSetList().empty()
                   || dynamic_cast<G4NeutronHPCaptureXS*>(store->GetDataSetList().back())==nullptr)
                    throw std::runtime_error("capture XS dataset differs from G4NeutronHPCaptureXS");
            }
            else if(p->GetProcessName()!="Transportation" && p->GetProcessName()!="StepLimiter"
                    && p->GetProcessName()!="UserSpecialCut") throw std::runtime_error("forbidden neutron process: "+p->GetProcessName());
        }
        if(elastic!=1 || capture!=1) throw std::runtime_error("simulation requires exactly elastic and capture neutron processes");
        d_.neutron_processes_verified=true;
    }
private:
    CoincidenceDiagnostics& d_;
};
} // namespace

void simulate_coincidence(const CoincidenceConfig& c,const IBDSourceSampler& source,
                          CoincidenceOutput& output,CoincidenceDiagnostics& diagnostics) {
    // Caller initializes the run-manager kernel before loading source particles.
    auto* run=G4RunManager::GetRunManager();
    if(!run) throw std::logic_error("run manager must precede source validation");
    auto engine=std::make_unique<CLHEP::RanecuEngine>();
    struct RestoreEngine {
        CLHEP::HepRandomEngine* previous;
        ~RestoreEngine() { G4Random::setTheEngine(previous); }
    } restore{G4Random::getTheEngine()};
    G4Random::setTheEngine(engine.get()); G4Random::setTheSeed(c.source.seed);
    auto detector=std::make_unique<CoincidenceDetector>(c,diagnostics); auto* detector_ptr=detector.get();
    run->SetUserInitialization(detector.release());
    run->SetUserInitialization(std::make_unique<CoincidencePhysics>(c).release());
    auto events=std::make_unique<CoincidenceEventAction>(c,output,diagnostics); auto* events_ptr=events.get();
    run->SetUserAction(std::make_unique<CoincidenceGenerator>(c,source,diagnostics).release());
    run->SetUserAction(events.release());
    run->SetUserAction(std::make_unique<CoincidenceStepping>(c,*detector_ptr,*events_ptr,diagnostics).release());
    run->SetUserAction(std::make_unique<CoincidenceTracking>().release());
    run->SetUserAction(std::make_unique<CoincidenceRunAction>(diagnostics).release());
    run->Initialize();
    run->BeamOn(static_cast<G4int>(c.source.events));
    if(diagnostics.generated_events!=c.source.events) throw std::runtime_error("generated-event count mismatch");
    // Restore the previous global engine before releasing this owned engine,
    // including exception paths and later run-manager destruction.
}
} // namespace tao
