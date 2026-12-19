#include "tao/Coincidence.hpp"
#include "tao/IBDSourceSampler.hpp"

#include <G4RunManager.hh>
#include <chrono>
#include <exception>
#include <iostream>
#include <memory>

int main(int argc,char** argv) {
    try {
        const auto config=tao::parse_coincidence_config(argc,argv);
        if(config.source.help) {std::cout << tao::coincidence_usage();return 0;}
        const auto start=std::chrono::steady_clock::now();
        auto run=std::make_unique<G4RunManager>();
        const tao::IBDSourceSampler source(config.source.source_table);
        tao::CoincidenceOutput output(config);
        tao::CoincidenceDiagnostics diagnostics;
        tao::simulate_coincidence(config,source,output,diagnostics);
        const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        output.finish(diagnostics,seconds,source.manifest());
        std::cout << "generated=" << diagnostics.generated_events << " captures=" << diagnostics.captures
                  << " invalid=" << diagnostics.invalid_events
                  << " transport_violations=" << diagnostics.transport_violations
                  << " capture_model_violations=" << diagnostics.capture_model_violations
                  << " max_transport_residual_mev=" << diagnostics.max_abs_transport_residual_mev
                  << " max_capture_model_residual_mev=" << diagnostics.max_abs_capture_model_residual_mev
                  << " seconds=" << seconds << '\n';
        if(diagnostics.invalid_events || diagnostics.transport_violations || diagnostics.capture_model_violations) {
            std::cerr << "FAILED scientific gate: retained diagnostic output only; do not promote to production\n";
            return 2;
        }
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "TAO coincidence simulation: " << error.what() << '\n';
        return 1;
    }
}
