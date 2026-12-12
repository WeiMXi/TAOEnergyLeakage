#include "tao/Core.h++"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tao {
namespace {
void increment(std::uint64_t& value) {
    if (value == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("uint64 event counter overflow");
    }
    ++value;
}
}
double Vec3::norm2() const noexcept { return x*x + y*y + z*z; }
double sphere_fraction(Vec3 pre, Vec3 post, double radius) {
    if (!(radius > 0) || !std::isfinite(radius)) throw std::invalid_argument("invalid sphere radius");
    const Vec3 d{post.x-pre.x, post.y-pre.y, post.z-pre.z};
    const double a = d.norm2();
    const double r2 = radius*radius;
    if (a <= scoring_epsilon_mm*scoring_epsilon_mm) return pre.norm2() <= r2 ? 1.0 : 0.0;
    const double b = pre.x*d.x + pre.y*d.y + pre.z*d.z;
    const double c = pre.norm2()-r2;
    const double discriminant = b*b-a*c;
    if (discriminant <= 0) return 0;
    const double root = std::sqrt(discriminant);
    // Stable quadratic roots avoid cancellation near the sphere surface.
    const double q = -b-std::copysign(root,b);
    double lo = q/a;
    double hi = (q != 0) ? c/q : (-b+root)/a;
    if (lo > hi) std::swap(lo,hi);
    return std::clamp(std::min(1.0,hi)-std::max(0.0,lo),0.0,1.0);
}
double volume_radius(double u, double radius) {
    if (!(u >= 0 && u <= 1) || !(radius >= 0) || !std::isfinite(radius)) {
        throw std::invalid_argument("invalid volume sampling arguments");
    }
    return radius*std::cbrt(u);
}
EnergyInterval energy_interval(std::size_t input_bin, double width, double threshold) {
    if (!(width > 0) || !std::isfinite(width) || !(threshold >= 0) || !std::isfinite(threshold)) {
        throw std::invalid_argument("invalid energy interval arguments");
    }
    const double low = static_cast<double>(input_bin)*width;
    const double high = static_cast<double>(input_bin+1)*width;
    return {std::max(low,threshold),high};
}
double sample_energy(EnergyInterval interval, double u, bool fixed_center) {
    if (!interval.physical() || !(u >= 0 && u < 1)) throw std::invalid_argument("invalid energy sampling interval");
    return fixed_center ? std::midpoint(interval.low,interval.high) : std::lerp(interval.low,interval.high,u);
}
double shell_radius(double u, double low, double high) {
    if (!(u >= 0 && u <= 1) || !(low >= 0) || !(high > low) || !std::isfinite(low) || !std::isfinite(high)) {
        throw std::invalid_argument("invalid shell sampling arguments");
    }
    if (u == 0) return low;
    if (u == 1) return high;
    return std::cbrt(low*low*low + u*(high*high*high - low*low*low));
}
double vertex_stratum_weight(double low, double high, double source_radius) {
    if (!(low >= 0) || !(high > low) || !(source_radius > 0) || !std::isfinite(source_radius) || high > source_radius) {
        throw std::invalid_argument("invalid vertex stratum arguments");
    }
    return (high*high*high - low*low*low)/(source_radius*source_radius*source_radius);
}
double stratum_weight(double vertex_weight, double band_low, double band_high) {
    if (!std::isfinite(vertex_weight) || !(band_low >= 0) || !(band_high > band_low) || !(band_high <= 1)) {
        throw std::invalid_argument("invalid stratum weight arguments");
    }
    return vertex_weight*(band_high-band_low);
}
double ibd_momentum(double kinetic_mev, double mass_mev) {
    if (!(kinetic_mev >= 0) || !(mass_mev > 0) || !std::isfinite(kinetic_mev) || !std::isfinite(mass_mev)) {
        throw std::invalid_argument("invalid momentum arguments");
    }
    return std::sqrt(kinetic_mev*kinetic_mev + 2*kinetic_mev*mass_mev);
}
IBDTnWindow ibd_tn_window(double t_positron_mev) {
    if (!(t_positron_mev >= 0) || !std::isfinite(t_positron_mev)) throw std::invalid_argument("invalid positron kinetic energy");
    const double p_e = ibd_momentum(t_positron_mev, ibd_electron_mass_mev);
    const double b = t_positron_mev + ibd_energy_release_mev - p_e; // = E_nu(T_n=0) - p_e
    const double c = t_positron_mev + ibd_energy_release_mev + p_e;
    if (!(b > 0) || !(ibd_neutron_mass_mev > c)) throw std::runtime_error("internal: no two-body T_n window");
    // p_e + p_n = E_nu gives T_n,min; p_n - p_e = E_nu gives T_n,max.
    return {b*b/(2*(ibd_neutron_mass_mev-b)), c*c/(2*(ibd_neutron_mass_mev-c))};
}
double ibd_neutrino_energy(double t_positron_mev, double t_neutron_mev) {
    if (!(t_positron_mev >= 0) || !(t_neutron_mev >= 0) || !std::isfinite(t_positron_mev) || !std::isfinite(t_neutron_mev)) {
        throw std::invalid_argument("invalid IBD kinetic energies");
    }
    return t_positron_mev + t_neutron_mev + ibd_energy_release_mev;
}
double ibd_cosine(double t_positron_mev, double t_neutron_mev) {
    const double p_e = ibd_momentum(t_positron_mev, ibd_electron_mass_mev);
    const double p_n = ibd_momentum(t_neutron_mev, ibd_neutron_mass_mev);
    const double enu = ibd_neutrino_energy(t_positron_mev, t_neutron_mev);
    // Degenerate momentum (p=0) makes the two-body solution undefined; IEEE
    // division by zero yields +/-inf, which ibd_kinematics_allowed rejects.
    return (enu*enu - p_e*p_e - p_n*p_n)/(2*p_e*p_n);
}
bool ibd_kinematics_allowed(double t_positron_mev, double t_neutron_mev) {
    if (!(t_positron_mev > 0) || !(t_neutron_mev > 0)) return false;
    if (!std::isfinite(t_positron_mev) || !std::isfinite(t_neutron_mev)) return false;
    const double cos = ibd_cosine(t_positron_mev, t_neutron_mev);
    return std::isfinite(cos) && cos >= -1 && cos <= 1;
}
double quantile_interpolate(std::span<const double> quantiles, double u) {
    const std::size_t n = quantiles.size();
    if (n < 2 || !(u >= 0 && u < 1)) throw std::invalid_argument("invalid quantile interpolation arguments");
    for (const double q: quantiles) if (!std::isfinite(q)) throw std::invalid_argument("nonfinite quantile value");
    // Nodes u_j=(j+0.5)/n map to x=j; extend linearly past the edge nodes.
    const double x = u*static_cast<double>(n) - 0.5;
    if (x <= 0) return quantiles[0] + x*(quantiles[1]-quantiles[0]);
    const double last = static_cast<double>(n-1);
    if (x >= last) return quantiles[n-1] + (x-last)*(quantiles[n-1]-quantiles[n-2]);
    const auto j = static_cast<std::size_t>(x);
    return std::lerp(quantiles[j],quantiles[j+1],x-static_cast<double>(j));
}
QuantileRange quantile_range(std::span<const double> quantiles, double value_low, double value_high) {
    const std::size_t n = quantiles.size();
    if (n < 2 || !(value_low >= 0) || !(value_high >= value_low) || !std::isfinite(value_low) || !std::isfinite(value_high)) {
        throw std::invalid_argument("invalid quantile range arguments");
    }
    // Breakpoints of the extended piecewise-linear quantile curve over u in [0,1]:
    // k=0 -> u=0 (lower edge extrapolation), k=1..n -> nodes u_k=(k-0.5)/n,
    // k=n+1 -> u=1 (upper edge extrapolation).
    std::vector<double> u(n+2), v(n+2);
    u[0]=0; v[0]=quantiles[0]-0.5*(quantiles[1]-quantiles[0]);
    for (std::size_t k=1;k<=n;++k) {
        u[k]=(static_cast<double>(k)-0.5)/static_cast<double>(n);
        v[k]=quantiles[k-1];
    }
    u[n+1]=1; v[n+1]=quantiles[n-1]+0.5*(quantiles[n-1]-quantiles[n-2]);
    for (std::size_t k=0;k<=n+1;++k) {
        if (!std::isfinite(v[k]) || (k>0 && v[k] < v[k-1])) throw std::invalid_argument("quantile row must be finite and non-decreasing");
    }
    // u_low = first u with Q(u) >= value_low; u_high = last u with Q(u) <= value_high.
    double u_low=-1, u_high=-1;
    for (std::size_t k=0;k<=n;++k) {
        if (v[k] >= value_low) { u_low=u[k]; break; }
        if (v[k+1] >= value_low) {
            u_low=u[k]+(value_low-v[k])/(v[k+1]-v[k])*(u[k+1]-u[k]);
            break;
        }
    }
    for (std::size_t k=n+1;k>=1;--k) {
        if (v[k] <= value_high) { u_high=u[k]; break; }
        if (v[k-1] <= value_high) {
            u_high=u[k-1]+(value_high-v[k-1])/(v[k]-v[k-1])*(u[k]-u[k-1]);
            break;
        }
    }
    if (u_low < 0 || u_high < 0 || !(u_low <= u_high)) return {}; // row support misses the value range
    return {u_low,u_high,true};
}
IBDDraw sample_ibd_kinematics(double t_positron_mev, std::span<const double> quantile_row,
                              const std::function<double()>& uniform,
                              double band_low, double band_high, IBDDrawStats* stats) {
    if (!(band_low >= 0) || !(band_high > band_low) || !(band_high <= 1) || !std::isfinite(band_low) || !std::isfinite(band_high)) {
        throw std::invalid_argument("invalid tn quantile band");
    }
    if (!(t_positron_mev >= 0) || !std::isfinite(t_positron_mev)) throw std::invalid_argument("invalid positron kinetic energy");
    const IBDTnWindow window=ibd_tn_window(t_positron_mev);
    if (window.t_n_max <= window.t_n_min) {
        // T_e+ = 0 degeneracy (measure zero, reachable as the first uniform draw
        // of the threshold bin): momentum conservation fixes T_n to one value.
        const double t_n=window.t_n_min;
        return {t_n,ibd_neutrino_energy(t_positron_mev,t_n),1.0};
    }
    const QuantileRange range=quantile_range(quantile_row,window.t_n_min,window.t_n_max);
    if (!range.found) {
        throw std::runtime_error("T_n quantile row support is disjoint from the exact two-body T_n window at this X (row/physics inconsistency)");
    }
    const double u_low=std::max(range.u_low,band_low);
    const double u_high=std::min(range.u_high,band_high);
    if (!(u_low <= u_high)) {
        throw std::runtime_error("tn quantile band does not overlap the kinematically allowed T_n range at this X");
    }
    if (stats && u_high-u_low < band_high-band_low) {
        ++stats->truncated_draws;
        stats->truncated_mass+=(band_high-band_low)-(u_high-u_low);
    }
    // Truncated quantile sampling: uniform u inside the exact allowed range gives
    // the same distribution as rejection sampling, but every draw is accepted.
    double u=u_low;
    if (u_high > u_low) {
        const double r=uniform();
        if (!(r >= 0 && r < 1)) throw std::invalid_argument("uniform generator outside [0,1)");
        u=u_low+r*(u_high-u_low);
    }
    const double t_n=quantile_interpolate(quantile_row,u);
    if (!std::isfinite(t_n) || t_n < 0) throw std::runtime_error("internal: truncated T_n draw left the physical domain");
    const double cos=ibd_cosine(t_positron_mev,t_n);
    // fp-level slack only: the endpoints of the truncated range sit exactly on
    // |cos|=1 and rounding can push them one ulp outside.
    if (!std::isfinite(cos) || cos < -1-1e-9 || cos > 1+1e-9) {
        throw std::runtime_error("internal: truncated T_n draw violates two-body closure");
    }
    return {t_n,ibd_neutrino_energy(t_positron_mev,t_n),cos};
}
Probability normalized(std::uint64_t count, std::uint64_t denominator) {
    if (count > denominator) throw std::logic_error("count exceeds row denominator");
    if (denominator == 0) return {};
    const double p = static_cast<double>(count)/static_cast<double>(denominator);
    return {p,p*(1.0-p)/static_cast<double>(denominator)};
}
Probability normalized_weighted(double cw, double cw2, double rw, double rw2) {
    if (!std::isfinite(cw) || !std::isfinite(cw2) || !std::isfinite(rw) || !std::isfinite(rw2)
        || cw < 0 || cw2 < 0 || rw < 0 || rw2 < 0 || cw > rw || cw2 > rw2)
        throw std::logic_error("invalid weighted moments");
    if (rw == 0) return {};
    const double p=cw/rw;
    const double variance=(cw2*(1-2*p)+p*p*rw2)/(rw*rw);
    return {p,std::max(0.0,variance)}; // nonnegative analytical form; fp cancellation only
}
int input_bin(double energy, std::size_t bins, double max_energy) {
    if (!std::isfinite(energy) || bins == 0 || bins > 100000 || !(max_energy > 0) || !std::isfinite(max_energy))
        throw std::invalid_argument("invalid input axis/energy");
    if (energy < 0) return -1;
    if (energy >= max_energy) return static_cast<int>(bins);
    return static_cast<int>(std::floor(energy/(max_energy/static_cast<double>(bins))));
}
Accumulator::Accumulator(std::size_t bins, double max_energy, bool weighted): bins_(bins),max_energy_(max_energy),weighted_(weighted) {
    if (bins == 0 || bins > 100000 || !(max_energy > 0) || !std::isfinite(max_energy)) {
        throw std::invalid_argument("invalid accumulator axis");
    }
    for (auto& m: matrices_) m.resize(cells()*cells());
    for (auto& d: denominators_) d.resize(cells());
    generated_.resize(cells());
    if (weighted_) {
        for (auto& m: matrices_w_) m.resize(cells()*cells());
        for (auto& m: matrices_w2_) m.resize(cells()*cells());
        for (auto& d: denominators_w_) d.resize(cells());
        for (auto& d: denominators_w2_) d.resize(cells());
        generated_w_.resize(cells()); generated_w2_.resize(cells());
    }
}
std::size_t Accumulator::output_cell(double energy) const {
    if (!std::isfinite(energy)) throw std::invalid_argument("nonfinite deposited energy");
    if (energy < 0) return 0;
    if (energy >= max_energy_) return bins_+1;
    return 1+static_cast<std::size_t>(energy/max_energy_*static_cast<double>(bins_));
}
void Accumulator::add(const EventData& e, bool local_scoring) {
    if (e.InputBin < -1 || e.InputBin > static_cast<int>(bins_)) throw std::out_of_range("event input bin");
    if (!std::isfinite(e.Weight) || e.Weight < 0 || !std::isfinite(e.Weight*e.Weight) || (!weighted_ && e.Weight != 1))
        throw std::invalid_argument("invalid event weight for response schema");
    const std::size_t x = static_cast<std::size_t>(e.InputBin+1);
    const double w=e.Weight, w2=w*w;
    auto add_moment=[](double& target,double value) {
        target+=value;
        if (!std::isfinite(target)) throw std::overflow_error("weight moment overflow");
    };
    increment(generated_[x]);
    if (weighted_) { add_moment(generated_w_[x],w); add_moment(generated_w2_[x],w2); }
    const std::array values{e.Eprompt,e.Tkin,e.Radius,e.EdepLS,e.EdepFV650,e.EdepFV800,e.EdepOutside,e.EscapeAvailable,e.KilledAtWindow,e.Tkin_n,e.EnergyResidual,e.Enu,e.CosNuPos};
    bool valid = std::all_of(values.begin(),values.end(),[](double v){return std::isfinite(v);});
    valid = valid && e.Eprompt >= 0 && e.Tkin >= 0 && e.Radius >= 0 && e.EdepLS >= 0 && e.EdepFV650 >= 0 && e.EdepFV800 >= 0 && e.EdepOutside >= 0 && e.EscapeAvailable >= 0 && e.KilledAtWindow >= 0 && e.Tkin_n >= 0;
    valid = valid && e.EdepFV650 <= e.EdepFV800+1e-9 && e.EdepFV800 <= e.EdepLS+1e-9 && (!e.InFV650 || e.InFV800);
    if (!valid) {
        increment(diagnostics.invalid_events);
        throw std::runtime_error("invalid event: refusing to export a biased response");
    }
    // Intrinsic available energy: T_e+ + 2 m_e + T_n (T_n=0 in positron mode).
    const double intrinsic = e.Eprompt + e.Tkin_n;
    diagnostics.max_positive_residual_mev = std::max(diagnostics.max_positive_residual_mev,e.EnergyResidual);
    diagnostics.max_abs_residual_mev = std::max(diagnostics.max_abs_residual_mev,std::abs(e.EnergyResidual));
    diagnostics.max_ls_excess_mev = std::max(diagnostics.max_ls_excess_mev,e.EdepLS-intrinsic);
    if (std::abs(e.EnergyResidual) > energy_tolerance_mev || e.EdepLS > intrinsic+energy_tolerance_mev) {
        increment(diagnostics.energy_violations);
    }
    const std::array selected{e.InFV650,e.InFV800};
    const std::array local{e.EdepFV650,e.EdepFV800};
    for (std::size_t fv=0; fv<2; ++fv) {
        if (!selected[fv]) continue;
        increment(denominators_[fv][x]);
        const auto y = output_cell(local_scoring ? local[fv] : e.EdepLS);
        increment(matrices_[fv][x*cells()+y]);
        const auto ly=output_cell(local[fv]);
        increment(matrices_[fv+2][x*cells()+ly]);
        if (weighted_) {
            add_moment(denominators_w_[fv][x],w); add_moment(denominators_w2_[fv][x],w2);
            add_moment(matrices_w_[fv][x*cells()+y],w); add_moment(matrices_w2_[fv][x*cells()+y],w2);
            add_moment(matrices_w_[fv+2][x*cells()+ly],w); add_moment(matrices_w2_[fv+2][x*cells()+ly],w2);
        }
    }
}
std::uint64_t Accumulator::count(std::size_t matrix,std::size_t x,std::size_t y) const {
    if (x >= cells() || y >= cells()) throw std::out_of_range("matrix cell");
    return matrices_.at(matrix).at(x*cells()+y);
}
const std::vector<std::uint64_t>& Accumulator::denominator(std::size_t fv) const { return denominators_.at(fv); }
double Accumulator::sum_w(std::size_t matrix,std::size_t x,std::size_t y) const {
    if (x >= cells() || y >= cells()) throw std::out_of_range("weighted matrix cell");
    return matrices_w_.at(matrix).at(x*cells()+y);
}
double Accumulator::sum_w2(std::size_t matrix,std::size_t x,std::size_t y) const {
    if (x >= cells() || y >= cells()) throw std::out_of_range("weighted matrix cell");
    return matrices_w2_.at(matrix).at(x*cells()+y);
}
const std::vector<double>& Accumulator::denominator_w(std::size_t fv) const { return denominators_w_.at(fv); }
const std::vector<double>& Accumulator::denominator_w2(std::size_t fv) const { return denominators_w2_.at(fv); }
std::uint64_t Accumulator::total_generated() const {
    std::uint64_t sum = 0;
    for (const auto count: generated_) {
        if (count > std::numeric_limits<std::uint64_t>::max()-sum) throw std::overflow_error("generated count overflow");
        sum += count;
    }
    return sum;
}
} // namespace tao
