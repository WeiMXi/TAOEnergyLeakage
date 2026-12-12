#include "tao/Coincidence.h++"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition,const char* text) {if(!condition) throw std::runtime_error(text);}
tao::CoincidenceEvent passing() {
    tao::CoincidenceEvent e;
    e.CaptureCount=1; e.Status=0; e.Radius=799;
    e.CaptureTimeNS=50000; e.DeltaRMM=499; e.DelayedDepositLS=8;
    return e;
}
}
int main() {
    try {
        const tao::CoincidenceConfig c;
        auto e=passing();tao::evaluate_coincidence(e,c);require(e.PassAll,"interior must pass");
        e=passing();e.CaptureTimeNS=2000;tao::evaluate_coincidence(e,c);require(!e.PassTime,"lower time boundary strict");
        e=passing();e.CaptureTimeNS=100000;tao::evaluate_coincidence(e,c);require(!e.PassTime,"upper time boundary strict");
        e=passing();e.DeltaRMM=500;tao::evaluate_coincidence(e,c);require(!e.PassDistance,"distance boundary strict");
        e=passing();e.DelayedDepositLS=4;tao::evaluate_coincidence(e,c);require(!e.PassEnergy,"lower energy boundary strict");
        e=passing();e.DelayedDepositLS=10;tao::evaluate_coincidence(e,c);require(!e.PassEnergy,"upper energy boundary strict");
        e=passing();e.Radius=800;tao::evaluate_coincidence(e,c);require(!e.InFV800 && !e.PassAll,"FV boundary strict");
        e=passing();e.CaptureCount=0;tao::evaluate_coincidence(e,c);require(!e.HasCapture && !e.PassAll,"missing capture rejects");
        e=passing();e.CaptureCount=2;tao::evaluate_coincidence(e,c);require(!e.HasCapture,"multiple candidates explicit");
        e=passing();e.Status=2;tao::evaluate_coincidence(e,c);require(!e.HasCapture,"outside capture not LS candidate");
        e=passing();e.DeltaRMM=std::numeric_limits<double>::quiet_NaN();tao::evaluate_coincidence(e,c);require(!e.PassAll,"nonfinite distance rejects");
        e=passing();e.Status=4;tao::evaluate_coincidence(e,c);require(!e.PassAll,"unknown Q cannot create candidate");
        e=passing();e.Radius=650;tao::evaluate_coincidence(e,c);require(!e.InFV650 && e.InFV800,"FV650 strict boundary");
        e=passing();e.CaptureTimeNS=std::numeric_limits<double>::infinity();tao::evaluate_coincidence(e,c);require(!e.PassAll,"nonfinite time rejects");
        e=passing();e.DelayedDepositLS=std::numeric_limits<double>::quiet_NaN();tao::evaluate_coincidence(e,c);require(!e.PassAll,"nonfinite energy rejects");
        e=passing();e.Radius=std::numeric_limits<double>::quiet_NaN();tao::evaluate_coincidence(e,c);require(!e.PassAll,"nonfinite radius rejects");
        require(std::abs(tao::expected_capture_q_mev(938.27,1875.62,939.565)-2.215)<1e-10,"independent mass Q");
        bool rejected=false;
        try {static_cast<void>(tao::expected_capture_q_mev(0,1,1));}catch(const std::invalid_argument&) {rejected=true;}
        require(rejected,"unknown nuclear mass rejects");
        const char* argv[]={"pilot","--production-matrices","--events","1000000","--source-table","source.root","--output","new.root","--job-id","production-test"};
        auto options=tao::parse_coincidence_config(10,const_cast<char**>(argv));
        require(options.production_matrices && !options.source.save_events && options.source.events==1000000,"production aggregate contract");
        const char* old[]={"pilot","--events","100001","--source-table","source.root","--output","new.root","--job-id","pilot-test"};
        rejected=false;
        try {static_cast<void>(tao::parse_coincidence_config(9,const_cast<char**>(old)));}catch(const std::invalid_argument&) {rejected=true;}
        require(rejected,"legacy pilot limit unchanged");
        std::cout << "coincidence cut boundaries and independent Q passed\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << error.what() << '\n';return 1;
    }
}
