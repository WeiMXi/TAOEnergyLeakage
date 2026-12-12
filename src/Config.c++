#include "tao/Config.h++"
#include "tao/ReactorSource.h++"

#include <G4PhysicalConstants.hh>
#include <G4SystemOfUnits.hh>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

#ifndef TAO_DEFAULT_IBD_TABLE
#define TAO_DEFAULT_IBD_TABLE "data/ibd_kinematics_table.root"
#endif

namespace tao {
namespace {
double number(std::string_view s) {
    double value{};
    const auto [end,ec] = std::from_chars(s.data(),s.data()+s.size(),value);
    if (ec != std::errc{} || end != s.data()+s.size() || !std::isfinite(value) || value < 0) {
        throw std::invalid_argument("expected a finite nonnegative number, got '"+std::string(s)+"'");
    }
    return value;
}
double signed_number(std::string_view s) {
    double value{};
    if(!s.empty() && s.front()=='+') s.remove_prefix(1);
    const auto [end,ec]=std::from_chars(s.data(),s.data()+s.size(),value);
    if(ec!=std::errc{} || end!=s.data()+s.size() || !std::isfinite(value))
        throw std::invalid_argument("expected a finite signed number, got '"+std::string(s)+"'");
    return value;
}
std::uint64_t integer(std::string_view s) {
    std::uint64_t value{};
    const auto [end,ec] = std::from_chars(s.data(),s.data()+s.size(),value);
    if (ec != std::errc{} || end != s.data()+s.size()) throw std::invalid_argument("expected unsigned integer, got '"+std::string(s)+"'");
    return value;
}
int bin_number(std::string_view s) {
    const auto n = integer(s);
    if (n >= Config::bins) throw std::invalid_argument("input bin must be in [0,2399]");
    return static_cast<int>(n);
}
std::vector<int> energy_bins(std::string_view csv) {
    std::vector<int> result;
    while (!csv.empty()) {
        const auto comma = csv.find(',');
        const auto field = csv.substr(0,comma);
        const double e = number(field);
        if (e >= Config::energy_max_mev) throw std::invalid_argument("requested energy must be in [0,12) MeV");
        // Snap floating representations of exact bin edges, then use the usual
        // [low,high) ROOT bin convention. This selects a bin, not a fixed energy.
        double scaled = e/Config::bin_width_mev;
        if (std::abs(scaled-std::round(scaled)) < 1e-10) scaled = std::round(scaled);
        result.push_back(static_cast<int>(std::floor(scaled)));
        if (comma == std::string_view::npos) break;
        csv.remove_prefix(comma+1);
        if (csv.empty()) throw std::invalid_argument("empty field in --energies");
    }
    if (result.empty()) throw std::invalid_argument("--energies requires a nonempty list");
    return result;
}
}
std::vector<ElementFraction> ls_element_fractions(const Config& c) {
    if (c.ls_composition == "hc")
        return {{"H", c.hydrogen_mass_fraction}, {"C", 1 - c.hydrogen_mass_fraction}};
    // GdLS literature recipe (LAB solvent + PPO + bis-MSB + Gd complex), mass fractions:
    //   H fixed at the official ROOT ratio (solvent + additives are all hydrocarbons,
    //   their H share differs by <1% of the total), trace N/O from ~3 g/L PPO and the
    //   Gd ligand shell, Gd from gd_mass_fraction (default 0.1 wt%), C = remainder.
    //   Absolute scale of the trace elements is sub-percent; only Gd is a real lever.
    const double nitrogen = 0.0004;
    const double oxygen = 0.0009;
    const double gd = c.gd_mass_fraction;
    const double carbon = 1 - c.hydrogen_mass_fraction - nitrogen - oxygen - gd;
    return {{"H", c.hydrogen_mass_fraction}, {"C", carbon}, {"N", nitrogen},
            {"O", oxygen}, {"Gd", gd}};
}

Config parse_config(int argc,char** argv) {
    Config c;
    c.threshold_mev = 2*electron_mass_c2/MeV;
    c.ibd_table = TAO_DEFAULT_IBD_TABLE;
    bool energies_given=false,range_given=false,per_bin_given=false,energy_sampling_given=false,events_given=false,proposal_given=false,source_table_given=false;
    bool reactor_given=false,beam_given=false,center_given=false,core_given=false;
    int first=0,last=Config::bins-1;
    for (int i=1;i<argc;++i) {
        const std::string_view key(argv[i]);
        if (key == "--help" || key == "-h") { c.help=true; continue; }
        if (key == "--save-events") { c.save_events=true; continue; }
        if (key == "--trace-energy-violations") { c.trace_energy_violations=true; continue; }
        if (key == "--vis") { c.vis=true; continue; }
        if(key=="--beam-direction" || key=="--reactor-center-mm" || key=="--core-axis") {
            if(i+3>=argc) throw std::invalid_argument("missing X Y Z values for "+std::string(key));
            const double x=signed_number(argv[++i]);
            const double y=signed_number(argv[++i]);
            const double z=signed_number(argv[++i]);
            if(key=="--beam-direction") { c.beam_direction={x,y,z}; beam_given=true; }
            else if(key=="--reactor-center-mm") { c.reactor_center_mm={x,y,z}; center_given=true; }
            else { c.core_axis={x,y,z}; core_given=true; }
            reactor_given=true;
            continue;
        }
        if (key == "--vertex-shell") {
            if (i+2 >= argc) throw std::invalid_argument("missing LOW HIGH values for --vertex-shell");
            c.vertex_shell_low_mm=number(argv[++i]);
            c.vertex_shell_high_mm=number(argv[++i]);
            c.vertex_shell_given=true;
            continue;
        }
        if (key == "--tn-quantile-band") {
            if (i+2 >= argc) throw std::invalid_argument("missing LO HI values for --tn-quantile-band");
            c.tn_band_low=number(argv[++i]);
            c.tn_band_high=number(argv[++i]);
            c.tn_band_given=true;
            continue;
        }
        if (i+1 >= argc) throw std::invalid_argument("missing value for "+std::string(key));
        const std::string_view v(argv[++i]);
        if (key == "--energies") { c.input_bins=energy_bins(v); energies_given=true; }
        else if (key == "--first-bin") { first=bin_number(v); range_given=true; }
        else if (key == "--last-bin") { last=bin_number(v); range_given=true; }
        else if (key == "--events-per-bin") { c.events_per_bin=integer(v); per_bin_given=true; }
        else if (key == "--events") { c.events=integer(v); events_given=true; }
        else if (key == "--source-table") { c.source_table=v; source_table_given=true; }
        else if (key == "--proposal-flat-fraction") { c.proposal_flat_fraction=number(v); proposal_given=true; }
        else if (key == "--neutrino-source") { c.neutrino_source=v; reactor_given=true; }
        else if (key == "--core-radius-mm") { c.core_radius_mm=number(v); core_given=true; reactor_given=true; }
        else if (key == "--core-height-mm") { c.core_height_mm=number(v); core_given=true; reactor_given=true; }
        else if (key == "--seed") {
            const auto seed=integer(v);
            if (seed == 0 || seed > 2147483646ULL) throw std::invalid_argument("seed must be in [1,2147483646] for RanecuEngine");
            c.seed=static_cast<long>(seed);
        }
        else if (key == "--job-id") c.job_id=v;
        else if (key == "--output") c.output=v;
        else if (key == "--scoring") c.scoring=v;
        else if (key == "--energy-sampling") { c.energy_sampling=v; energy_sampling_given=true; }
        else if (key == "--vis-macro") { c.vis_macro=v; c.vis=true; }
        else if (key == "--ui") { c.ui=v; c.vis=true; }
        else if (key == "--source") c.source=v;
        else if (key == "--em") c.em=v;
        else if (key == "--annihilation") c.annihilation=v;
        else if (key == "--mode") c.mode=v;
        else if (key == "--prompt-window-ns") c.prompt_window_ns=number(v);
        else if (key == "--ibd-table") c.ibd_table=v;
        else if (key == "--ls-radius-mm") c.ls_radius_mm=number(v);
        else if (key == "--ls-density-g-cm3") c.ls_density_g_cm3=number(v);
        else if (key == "--ls-composition") c.ls_composition=v;
        else if (key == "--ls-gd-mass-fraction") c.gd_mass_fraction=number(v);
        else if (key == "--source-radius-mm") c.source_radius_mm=number(v);
        else if (key == "--world-radius-mm") c.world_radius_mm=number(v);
        else if (key == "--cut-mm") c.cut_mm=number(v);
        else if (key == "--max-step-mm") c.max_step_mm=number(v);
        else if (key == "--acrylic-thickness-mm") c.acrylic_thickness_mm=number(v);
        else if (key == "--buffer-thickness-mm") c.buffer_thickness_mm=number(v);
        else if (key == "--acrylic-material") c.acrylic_material=v;
        else if (key == "--buffer-material") c.buffer_material=v;
        else throw std::invalid_argument("unknown option "+std::string(key));
    }
    if (c.help) return c;
    if (energies_given && range_given) throw std::invalid_argument("--energies and --first-bin/--last-bin are mutually exclusive");
    if (first > last) throw std::invalid_argument("first bin exceeds last bin");
    if (range_given) for (int bin=first;bin<=last;++bin) c.input_bins.push_back(bin);
    if (c.mode == "ibd-forward") {
        if (energies_given || range_given || per_bin_given || energy_sampling_given || c.vertex_shell_given || c.tn_band_given)
            throw std::invalid_argument("ibd-forward forbids legacy input-row energy selectors, events-per-bin, energy-sampling, vertex and Tn strata");
        if (!events_given || c.events == 0 || c.events > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("ibd-forward requires --events in [1,INT_MAX]");
        if (c.source_table.empty()) throw std::invalid_argument("ibd-forward requires --source-table PATH");
        if (c.source != "uniform" || c.source_radius_mm != 800)
            throw std::invalid_argument("ibd-forward requires the uniform R800 source");
        c.energy_sampling="source-cdf-continuous";
    } else {
        if (events_given || proposal_given || source_table_given) throw std::invalid_argument("--events, --source-table and --proposal-flat-fraction require ibd-forward");
        if (!energies_given && !range_given) c.input_bins=energy_bins("1.2,2,4,6,8");
    }
    if(reactor_given && c.mode!="ibd-forward") throw std::invalid_argument("reactor source options require --mode ibd-forward");
    if(beam_given && c.neutrino_source!="parallel") throw std::invalid_argument("--beam-direction requires --neutrino-source parallel");
    if(center_given && c.neutrino_source!="point" && c.neutrino_source!="cylinder") throw std::invalid_argument("--reactor-center-mm requires point or cylinder");
    if(core_given && c.neutrino_source!="cylinder") throw std::invalid_argument("core dimensions/axis require --neutrino-source cylinder");
    if(c.mode=="ibd-forward") {
        const ReactorSource source({c.neutrino_source,c.beam_direction,c.reactor_center_mm,c.core_axis,
                                    c.core_radius_mm,c.core_height_mm,c.source_radius_mm});
        c.beam_direction=source.config().beam_direction;
        c.core_axis=source.config().axis;
    }
    if (c.proposal_flat_fraction > 1) throw std::invalid_argument("proposal flat fraction must be in [0,1]");
    std::sort(c.input_bins.begin(),c.input_bins.end());
    if (std::adjacent_find(c.input_bins.begin(),c.input_bins.end()) != c.input_bins.end()) throw std::invalid_argument("duplicate selected input bins");
    if (c.events_per_bin == 0 || c.events_per_bin > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) throw std::invalid_argument("events per bin must be in [1,INT_MAX]");
    if (c.scoring != "ls" && c.scoring != "fv") throw std::invalid_argument("--scoring must be ls or fv");
    if (c.source != "uniform" && c.source != "center" && c.source != "shell") throw std::invalid_argument("--source must be uniform, center or shell");
    if (c.energy_sampling == "fixed") c.energy_sampling="fixed-center";
    if (c.mode != "ibd-forward" && c.energy_sampling != "uniform" && c.energy_sampling != "fixed-center") throw std::invalid_argument("--energy-sampling must be uniform or fixed-center");
    if (c.em != "option4" && c.em != "livermore") throw std::invalid_argument("--em must be option4 or livermore");
    if (c.annihilation != "two-gamma" && c.annihilation != "native") throw std::invalid_argument("--annihilation must be two-gamma or native");
    if (!c.ui.empty() && c.ui != "qt") throw std::invalid_argument("--ui must be qt");
    if (!c.ui.empty() && c.mode != "ibd-forward") throw std::invalid_argument("--ui qt requires --mode ibd-forward (interactive beamOn uses the global forward generator)");
    if (c.mode != "positron" && c.mode != "ibd" && c.mode != "ibd-forward") throw std::invalid_argument("--mode must be positron, ibd or ibd-forward");
    if (!(c.prompt_window_ns > 0) || !std::isfinite(c.prompt_window_ns)) throw std::invalid_argument("prompt window must be a positive number of ns");
    if (c.ibd_table.empty()) throw std::invalid_argument("empty IBD kinematics table path");
    if (c.vertex_shell_given) {
        if (c.source != "uniform") throw std::invalid_argument("--vertex-shell requires --source uniform (center/shell sources have no stratum volume)");
        if (!(c.vertex_shell_low_mm < c.vertex_shell_high_mm)) throw std::invalid_argument("vertex shell requires LOW < HIGH");
        if (c.vertex_shell_high_mm > c.source_radius_mm) throw std::invalid_argument("vertex shell must stay within the source radius");
    }
    if (c.tn_band_given) {
        if (c.mode != "ibd") throw std::invalid_argument("--tn-quantile-band requires --mode ibd (no T_n exists in positron mode)");
        if (!(c.tn_band_low < c.tn_band_high) || !(c.tn_band_high <= 1)) throw std::invalid_argument("tn quantile band requires 0 <= LO < HI <= 1");
    }
    if (!(c.ls_radius_mm > 0 && c.cut_mm > 0 && c.max_step_mm > 0)) throw std::invalid_argument("LS radius, production cut and max step must be positive");
    if (c.ls_composition != "hc" && c.ls_composition != "gdls") throw std::invalid_argument("--ls-composition must be hc or gdls");
    if (!(c.ls_density_g_cm3 > 0) || !std::isfinite(c.ls_density_g_cm3)) throw std::invalid_argument("LS density must be a positive number of g/cm3");
    if (!(c.gd_mass_fraction >= 0 && c.gd_mass_fraction < 0.05) || !std::isfinite(c.gd_mass_fraction)) throw std::invalid_argument("Gd mass fraction must be in [0,0.05)");
    if (c.ls_composition == "gdls") {
        const double fixed = c.hydrogen_mass_fraction + 0.0004 + 0.0009 + c.gd_mass_fraction;
        if (!(c.hydrogen_mass_fraction > 0 && fixed < 1)) throw std::invalid_argument("GdLS element fractions must leave positive carbon share");
    }
    if (c.source != "center" && c.source_radius_mm > c.ls_radius_mm) throw std::invalid_argument("source radius exceeds LS radius");
    // A shell exactly on the LS surface would put primaries on a Geant4 material
    // boundary; require strict interior to avoid ambiguous pre-step volume logic.
    if (c.source == "shell" && c.source_radius_mm >= c.ls_radius_mm) throw std::invalid_argument("shell source radius must be strictly inside the LS surface");
    const double outer=c.ls_radius_mm+c.acrylic_thickness_mm+c.buffer_thickness_mm;
    if (!std::isfinite(outer) || !(c.world_radius_mm > outer)) throw std::invalid_argument("world must strictly enclose LS and all outer layers");
    if (!c.vertex_shell_given) { // effective stratum = full source ball
        c.vertex_shell_low_mm=0;
        c.vertex_shell_high_mm=c.source_radius_mm;
    }
    if (c.output.empty()) throw std::invalid_argument("empty output path");
    if (std::filesystem::exists(c.output) || std::filesystem::is_symlink(c.output)) throw std::invalid_argument("refusing existing output: "+c.output);
    if (c.job_id.empty()) c.job_id=std::filesystem::path(c.output).filename().string()+"-seed"+std::to_string(c.seed);
    if (c.acrylic_material.empty() || c.buffer_material.empty()) throw std::invalid_argument("empty NIST material name");
    return c;
}
std::string usage() {
    return R"(TAOLeakage: sequential Geant4 e+ energy-deposition simulation (simplified geometry)
Usage: tao_leakage [options]
  --energies 1.2,2,4,6,8   Select containing [low,high) input bins (default list)
  --first-bin N --last-bin N  Alternative 0-based inclusive bin range [0,2399]
  --events-per-bin N       Positive generated events per physical selected bin (1000)
  --seed N                RanecuEngine seed in [1,2147483646] (12345)
  --job-id TEXT           Unique provenance ID (default output basename + seed)
  --output PATH           New ROOT file only; overwrite is refused (tao_leakage.root)
  --save-events           Save every event, including unselected/zero-deposit events
  --trace-energy-violations  Buffer steps and print only energy-violating events
  --vis                   Open a Geant4 visualisation window for the run (OGL by
                          default): detector + accumulated trajectories. Physics
                          and output are unchanged; run a small event count
  --vis-macro PATH        Execute a Geant4 UI macro before the run (implies
                          --vis); full control of viewer, style and screenshots,
                          e.g. /vis/open OGLSQt (Qt panel), /vis/ogl/printEPS
                          file.eps; ready-made macro: macros/vis_oglqt.mac
  --ui qt                 Start the interactive Qt session panel (G4UIQt): G4
                          command-tree switches (/run, /vis, /tracking, ...),
                          macro load/save, event-loop control. Implies --vis;
                          requires --mode ibd-forward. The run is driven from
                          the GUI (/run/beamOn N); output is written when the
                          session quits, recording the generated count
  --scoring ls|fv         Canonical matrix deposit scoring (ls)
  --energy-sampling uniform|fixed-center  Energy within valid bin interval (uniform)
                          'fixed' is an alias for fixed-center
  --source uniform|center|shell          Vertex source mode (uniform)
  --source-radius-mm R    Uniform-ball or shell radius (800); ignored for center
  --ls-radius-mm R        Simplified LS radius (900)
  --ls-density-g-cm3 D    LS mass density (0.916, the official cold -50 C value)
  --ls-composition hc|gdls  LS element model: hc = H+C baseline; gdls adds the
                          N/O/Gd mass fractions of the LAB+PPO+Gd recipe (hc)
  --ls-gd-mass-fraction F Gd loading for gdls, [0,0.05) (0.001 = 0.1 wt%)
  --world-radius-mm R     Vacuum-world radius (1200), must enclose all layers
  --acrylic-thickness-mm R --acrylic-material NIST_NAME  (0, G4_PLEXIGLASS)
  --buffer-thickness-mm R --buffer-material NIST_NAME   (0, G4_WATER)
  --em option4|livermore  Electromagnetic physics only (option4)
  --annihilation native|two-gamma  Native G4eplusTo2or3GammaModel (default;
                          conserving on Geant4 >= 11.4.2). two-gamma pins
                          G4eeToTwoGammaModel to reproduce legacy runs
  --mode positron|ibd|ibd-forward  Primary generation (positron, reproducible default)
  --events N --source-table PATH  Global forward generation; N includes X flows/FV rejection
  --neutrino-source isotropic|parallel|point|cylinder  Forward spatial source (isotropic)
                          isotropic/parallel: uniform R800 vertices. point/cylinder:
                          exact joint core/vertex 1/L^2 rejection, spatial weight=1.
  --beam-direction X Y Z  Parallel-beam direction, normalized (1 0 0); signed components
  --reactor-center-mm X Y Z  Point/cylinder source center (-43200 0 0), TS1 43.2 m
                          Coordinate convention, not surveyed coordinates
  --core-axis X Y Z       Cylinder axis normalized (0 0 1)
  --core-radius-mm R --core-height-mm H  Effective uniform cylinder (1850, 4200 mm)
                          Published TAO effective-core sizes; not a fuel-rod power map.
                          Same energy spectrum throughout core; P_ee=1.
  --proposal-flat-fraction ETA  Forward E_nu mixture proposal fraction [0,1] (0)
                          ETA>0 writes weighted schema v2, not a unit-count kernel.
                          Forward forbids legacy energy selectors and strata.
                          Legacy positron/ibd modes remain reproducible controls.
                          ibd: e+ + n from nu p -> e+ n at one vertex; T_e+ = X-2m_e,
                          T_n from the per-row quantile table, E_nu = T_e+ + T_n + 1.804,
                          e+/n opening angle fixed by momentum conservation
  --prompt-window-ns T    Prompt time window (200). When the event global time
                          exceeds it, every residual track is killed and its
                          remaining available energy (e-:T, gamma:E, e+:T+2me,
                          n:T, ion:T) is booked as KilledAtWindow, so deposits
                          outside the window (e.g. mus-scale capture gammas) are
                          excluded from Edep. Must be positive
  --vertex-shell LOW HIGH Restrict uniform-source vertices to the mm shell
                          [LOW,HIGH], volume-uniform r=(LOW^3+u(HIGH^3-LOW^3))^(1/3);
                          variance-reduction stratum; manifest records
                          vertex_shell_mm and stratum_weight. Requires --source
                          uniform and 0<=LOW<HIGH<=source radius
  --tn-quantile-band LO HI  Sample T_n only from quantile band u in [LO,HI) of the
                          per-row table (0<=LO<HI<=1, default 0,1); stratum for rare
                          high-T_n tails. Requires --mode ibd
  --ibd-table PATH        IBD TnQuantiles table ROOT file (ibd mode; default
                          simulations/TAOLeakage/data/ibd_kinematics_table.root)
  --cut-mm R              Global production range cut (0.1)
  --max-step-mm R         Charged-particle maximum step in LS (1)
  --help                 Show help, do not run
Axes: 2400 bins, 0..12 MeV. e+ kinetic energy = Eprompt - 2*m_e (Geant4 constant).
FV650/FV800 are vertex selections and radial scoring, never physical boundaries.
FV deposits use straight-step path fractions for ALL edep, an approximation.
ibd mode: neutron transport is HP ELASTIC SCATTERING ONLY - neutron capture and
inelastic are deliberately disabled (their nuclear Q values would break prompt
window accounting). Recoil H/C ionisation deposits are scored like any other edep.
Energy closure: T_e+ + 2m_e + T_n = EdepLS + EdepOutside + EscapeAvailable
+ KilledAtWindow + residual; positron mode has T_n = KilledAtWindow = 0.
No optical physics, Birks quenching, nonlinearity, resolution or manual gammas.
)";
}
} // namespace tao
