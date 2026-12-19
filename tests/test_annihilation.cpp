#include <G4DynamicParticle.hh>
#include <G4Electron.hh>
#include <G4Gamma.hh>
#include <G4PhysicalConstants.hh>
#include <G4Positron.hh>
#include <G4Version.hh>
#include <G4VEmModel.hh>
#include <G4eeToTwoGammaModel.hh>
#include <G4eplusTo3GammaOKVIModel.hh>
#include <Randomize.hh>
#include <CLHEP/Random/RanecuEngine.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check_model(G4VEmModel& model,const G4ParticleDefinition* positron,
                 unsigned multiplicity,double kinetic_mev,unsigned samples) {
    double max_energy=0,max_momentum=0;
    constexpr double tolerance_mev=1e-9;
    for(unsigned i=0;i<samples;++i) {
        const double z=2*G4UniformRand()-1,phi=CLHEP::twopi*G4UniformRand();
        const double radial=std::sqrt(1-z*z);
        G4DynamicParticle primary(positron,{radial*std::cos(phi),radial*std::sin(phi),z},kinetic_mev);
        std::vector<G4DynamicParticle*> raw;
        model.SampleSecondaries(&raw,nullptr,&primary,0,0);
        // The models transfer their secondary ownership to the caller.
        std::vector<std::unique_ptr<G4DynamicParticle>> secondaries;
        for(auto* particle:raw) secondaries.emplace_back(particle);
        if(secondaries.size()!=multiplicity) throw std::runtime_error("unexpected annihilation multiplicity");
        double energy=0;
        G4ThreeVector momentum;
        for(const auto& particle:secondaries) {
            if(particle->GetDefinition()!=G4Gamma::Definition()) throw std::runtime_error("non-gamma annihilation secondary");
            energy+=particle->GetTotalEnergy();
            momentum+=particle->GetMomentum();
        }
        const double delta_energy=std::abs(kinetic_mev+2*positron->GetPDGMass()-energy);
        const double delta_momentum=(primary.GetMomentum()-momentum).mag();
        if(!std::isfinite(delta_energy) || !std::isfinite(delta_momentum)) throw std::runtime_error("nonfinite model result");
        max_energy=std::max(max_energy,delta_energy);
        max_momentum=std::max(max_momentum,delta_momentum);
    }
    std::cout << std::setprecision(17) << model.GetName() << " isotropic N=" << samples
              << " kinetic_MeV=" << kinetic_mev << " max_abs_delta_E_MeV=" << max_energy
              << " max_delta_p_MeV=" << max_momentum << '\n';
    if(max_energy>=tolerance_mev || max_momentum>=tolerance_mev)
        throw std::runtime_error("annihilation four-momentum conservation failed for "+model.GetName());
}
}

int main() {
    try {
        CLHEP::RanecuEngine engine;
        auto* previous=G4Random::getTheEngine();
        struct Restore {
            CLHEP::HepRandomEngine* previous;
            ~Restore() { G4Random::setTheEngine(previous); }
        } restore{previous};
        G4Random::setTheEngine(&engine);
        G4Random::setTheSeed(202610201);
        G4Electron::Definition();
        G4Gamma::Definition();
        auto* positron=G4Positron::Definition();
        G4eeToTwoGammaModel two;
        G4eplusTo3GammaOKVIModel three;
        two.Initialise(positron,{});
        three.Initialise(positron,{});
        std::cout << "geant4_version=" << G4Version << '\n';
        // Forced three-gamma tests detect the old rare branch without requiring
        // millions of full detector events. Both energy and momentum are checked.
        // SampleSecondaries is the in-flight interface. Zero-energy annihilation
        // is handled by the process AtRest interface and tested by detector smoke
        // runs; calling the in-flight interface at T=0 is outside its domain.
        for(const double kinetic_mev:{0.01,0.2,8.0,20.0}) {
            check_model(two,positron,2,kinetic_mev,1000);
            check_model(three,positron,3,kinetic_mev,1000);
        }
    } catch(const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
