#include "tao/Coincidence.hpp"

#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace tao {
namespace {
double number(std::string_view text) {
    double value{};
    const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),value);
    if(error!=std::errc{} || end!=text.data()+text.size() || !std::isfinite(value))
        throw std::invalid_argument("invalid finite number: "+std::string(text));
    return value;
}
std::uint64_t integer(std::string_view text) {
    std::uint64_t value{};
    const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),value);
    if(error!=std::errc{} || end!=text.data()+text.size())
        throw std::invalid_argument("invalid unsigned integer: "+std::string(text));
    return value;
}
}

CoincidenceConfig parse_coincidence_config(int argc,char** argv) {
    CoincidenceConfig c;
    c.source.mode="ibd-forward";
    c.source.ls_composition="gdls";
    c.source.neutrino_source="cylinder";
    c.source.proposal_flat_fraction=0.5;
    c.source.save_events=true;
    c.source.output="";
    for(int i=1;i<argc;++i) {
        const std::string_view key(argv[i]);
        if(key=="--help" || key=="-h") {c.source.help=true;continue;}
        if(key=="--production-matrices") {c.production_matrices=true;continue;}
        if(i+1>=argc) throw std::invalid_argument("missing value for "+std::string(key));
        const std::string_view value(argv[++i]);
        if(key=="--events") c.source.events=integer(value);
        else if(key=="--seed") {
            const auto seed=integer(value);
            if(seed==0 || seed>static_cast<std::uint64_t>(std::numeric_limits<long>::max()))
                throw std::invalid_argument("invalid positive seed");
            c.source.seed=static_cast<long>(seed);
        }
        else if(key=="--source-table") c.source.source_table=value;
        else if(key=="--output") c.source.output=value;
        else if(key=="--job-id") c.source.job_id=value;
        else if(key=="--ls-composition") c.source.ls_composition=value;
        else if(key=="--gd-mass-fraction") c.source.gd_mass_fraction=number(value);
        else if(key=="--density") c.source.ls_density_g_cm3=number(value);
        else if(key=="--proposal-flat-fraction") c.source.proposal_flat_fraction=number(value);
        else if(key=="--prompt-window-ns") c.source.prompt_window_ns=number(value);
        else if(key=="--horizon-us") c.transport_horizon_ns=1000*number(value);
        else throw std::invalid_argument("unknown coincidence option: "+std::string(key));
    }
    if(c.source.help) return c;
    const auto event_limit=c.production_matrices?1000000ULL:100000ULL;
    if(c.source.events==0 || c.source.events>event_limit)
        throw std::invalid_argument(c.production_matrices?"production shard requires 1..1000000 events":"event-tree mode requires 1..100000 events");
    if(c.production_matrices) c.source.save_events=false;
    if(c.source.source_table.empty() || c.source.output.empty() || c.source.job_id.empty())
        throw std::invalid_argument("--source-table, --output and --job-id are required");
    if(c.source.ls_composition!="gdls" && c.source.ls_composition!="hc")
        throw std::invalid_argument("composition must be gdls or hc");
    if(c.source.gd_mass_fraction<0 || c.source.gd_mass_fraction>=0.1 || c.source.ls_density_g_cm3<=0)
        throw std::invalid_argument("invalid material configuration");
    if(c.source.proposal_flat_fraction<0 || c.source.proposal_flat_fraction>1)
        throw std::invalid_argument("proposal fraction must be in [0,1]");
    if(c.source.prompt_window_ns<=0 || c.source.prompt_window_ns>=c.time_min_ns
       || c.transport_horizon_ns<=c.time_max_ns || c.transport_horizon_ns>1000000)
        throw std::invalid_argument("require prompt window < 2us and 100us < horizon <= 1ms");
    return c;
}

std::string coincidence_usage() {
    return "TAO truth-assisted IBD coincidence simulation (no muon veto; not reconstructed selection)\n"
           "  --events 1..100000 --source-table PATH --output NEW.root --job-id ID\n"
           "  [--seed N] [--ls-composition gdls|hc] [--gd-mass-fraction 0.001]\n"
           "  [--density 0.916] [--proposal-flat-fraction 0.5]\n"
           "  [--prompt-window-ns 200] [--horizon-us 200]\n"
           "  [--production-matrices] Online raw matrix moments, no Events; max1000000 per shard.\n"
           "Cuts: 2<dt<100 us, dr<500 mm, truth Rprompt<800 mm, 4<Edelayed,dep<10 MeV.\n";
}

void evaluate_coincidence(CoincidenceEvent& e,const CoincidenceConfig& c) {
    e.InFV650=std::isfinite(e.Radius) && e.Radius>=0 && e.Radius<650;
    e.InFV800=std::isfinite(e.Radius) && e.Radius>=0 && e.Radius<800;
    e.HasCapture=e.CaptureCount==1 && e.Status==0;
    e.PassTime=e.HasCapture && std::isfinite(e.CaptureTimeNS)
        && e.CaptureTimeNS>c.time_min_ns && e.CaptureTimeNS<c.time_max_ns;
    e.PassDistance=e.HasCapture && std::isfinite(e.DeltaRMM)
        && e.DeltaRMM>=0 && e.DeltaRMM<c.distance_max_mm;
    e.PassEnergy=e.HasCapture && std::isfinite(e.DelayedDepositLS)
        && e.DelayedDepositLS>c.delayed_min_mev && e.DelayedDepositLS<c.delayed_max_mev;
    e.PassAll=e.InFV800 && e.PassTime && e.PassDistance && e.PassEnergy;
}

double expected_capture_q_mev(double target,double residual,double neutron) {
    if(!std::isfinite(target) || !std::isfinite(residual) || !std::isfinite(neutron)
       || target<=0 || residual<=0 || neutron<=0)
        throw std::invalid_argument("capture Q requires independently known positive nuclear masses");
    const auto q=target+neutron-residual;
    if(q<=0 || q>=30) throw std::invalid_argument("unexpected radiative-capture Q");
    return q;
}
} // namespace tao
