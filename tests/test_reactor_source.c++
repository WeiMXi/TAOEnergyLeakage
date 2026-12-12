#include "tao/ReactorSource.h++"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using tao::ReactorSample;
using tao::ReactorSource;
using tao::ReactorSourceConfig;
using tao::Vec3;
constexpr std::size_t draws = 100000;

void check(bool condition, const std::string& label) {
    if (!condition) throw std::runtime_error("test failed: " + label);
}
void close(double actual, double expected, const std::string& label, double tolerance = 1e-12) {
    check(std::isfinite(actual) && std::abs(actual-expected) <= tolerance,
          label + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
}
template<class F> void rejects(F&& fn, const std::string& label) {
    bool threw = false;
    try { fn(); } catch (const std::exception&) { threw = true; }
    check(threw, label);
}
double norm(Vec3 a) { return std::hypot(a.x, a.y, a.z); }
double dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
Vec3 subtract(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
Vec3 scaled(Vec3 a, double b) { return {a.x*b, a.y*b, a.z*b}; }
Vec3 add(Vec3 a, Vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
Vec3 cyclic(Vec3 a) { return {a.z, a.x, a.y}; }
void close_vec(Vec3 actual, Vec3 expected, const std::string& label, double tolerance = 1e-12) {
    close(actual.x, expected.x, label + " x", tolerance);
    close(actual.y, expected.y, label + " y", tolerance);
    close(actual.z, expected.z, label + " z", tolerance);
}
struct RNG {
    std::mt19937_64 engine;
    std::function<double()> uniform;
    explicit RNG(std::uint64_t seed): engine(seed), uniform([this] {
        // Exactly [0,1), independent of standard-library distribution details.
        return static_cast<double>(engine() >> 11)*0x1.0p-53;
    }) {}
};
struct Sequence {
    std::vector<double> values;
    std::size_t index{};
    std::function<double()> uniform{[this] {
        if (index == values.size()) throw std::runtime_error("scripted RNG exhausted");
        return values[index++];
    }};
};
struct Moment {
    double mean{}, m2{};
    std::size_t n{};
    void add(double x) {
        ++n;
        const double delta = x-mean;
        mean += delta/static_cast<double>(n);
        m2 += delta*(x-mean);
    }
    [[nodiscard]] double error() const {
        return std::sqrt(m2/(static_cast<double>(n-1)*static_cast<double>(n)));
    }
    void agrees(double expected, const std::string& label, double numerical_slack = 1e-8) const {
        close(mean, expected, label, 6*error()+numerical_slack);
    }
};
struct Stats {
    std::array<Moment, 3> vertex, emission, direction;
    Moment r2, fv, attempts, axial, radial2;
};
Stats monte_carlo(const ReactorSource& source, std::uint64_t seed) {
    RNG rng(seed);
    const auto& c = source.config();
    Stats stats;
    for (std::size_t i = 0; i < draws; ++i) {
        const ReactorSample s = source.sample(rng.uniform);
        const double radius = norm(s.vertex_mm);
        check(radius <= c.vertex_radius_mm*(1+2e-15), "vertex inside generating ball");
        close(norm(s.neutrino_direction), 1, "unit neutrino direction", 3e-15);
        check(s.attempts >= 1 && s.attempts <= ReactorSource::maximum_attempts, "attempt count range");
        if (s.has_emission) {
            const Vec3 incoming = subtract(s.vertex_mm, s.emission_mm);
            close(s.baseline_mm, norm(incoming), "baseline is vertex minus source", 2e-12*norm(incoming));
            check(s.baseline_mm >= source.minimum_baseline_mm()*(1-1e-14), "conservative rejection baseline bound");
            close_vec(s.neutrino_direction, scaled(incoming, 1/s.baseline_mm), "incoming direction sign", 2e-15);
            if (c.model == "point") close_vec(s.emission_mm, c.center_mm, "point emission at center");
            else {
                const Vec3 offset = subtract(s.emission_mm, c.center_mm);
                const double axial = dot(offset, c.axis);
                const double radial = norm(subtract(offset, scaled(c.axis, axial)));
                check(std::abs(axial) <= c.height_mm/2+1e-10, "emission inside cylinder axial range");
                check(radial <= c.radius_mm+1e-10, "emission inside cylinder disk");
                stats.axial.add(axial);
                stats.radial2.add(radial*radial);
            }
        } else {
            check(c.model == "isotropic" || c.model == "parallel", "physical models carry emission");
            close(s.baseline_mm, 0, "nonphysical models have no baseline");
        }
        const std::array vx{s.vertex_mm.x, s.vertex_mm.y, s.vertex_mm.z};
        const std::array sx{s.emission_mm.x, s.emission_mm.y, s.emission_mm.z};
        const std::array nu{s.neutrino_direction.x, s.neutrino_direction.y, s.neutrino_direction.z};
        for (std::size_t j = 0; j < 3; ++j) {
            stats.vertex[j].add(vx[j]);
            stats.emission[j].add(sx[j]);
            stats.direction[j].add(nu[j]);
        }
        stats.r2.add(radius*radius);
        stats.fv.add(radius <= 650 ? 1.0 : 0.0);
        stats.attempts.add(static_cast<double>(s.attempts));
    }
    return stats;
}

// Independent deterministic reference: analytically integrate the spherical
// vertex's inverse-square kernel using its absolutely convergent R/d series.
// A = E_ball[1/L^2], M = E_ball[(vertex dot s_hat)/L^2]. The k=1 moment
// gives <vertex dot s_hat> ~ 2 R^2/(5d), but we keep higher orders (the leading
// far-field expression is not exact for a nearby point source).
struct BallIntegral { double weight{}, longitudinal_moment{}; };
BallIntegral ball_integral(double distance, double radius) {
    check(distance > radius, "reference ball separated from source");
    const double t2 = (radius/distance)*(radius/distance);
    double power = 1;
    BallIntegral integral;
    for (int k = 0; k < 80; ++k) {
        const double kd = static_cast<double>(k);
        const double term = 3*power/((2*kd+1)*(2*kd+3));
        integral.weight += term/(distance*distance);
        if (k > 0) {
            integral.longitudinal_moment += 6*kd*power/((2*kd-1)*(2*kd+1)*(2*kd+3)*distance);
        }
        power *= t2;
        if (power < 1e-25) break;
    }
    return integral;
}
struct Reference {
    double weight{}, fv{}, axial{}, radial2{};
    Vec3 vertex{}, emission{};
};
Reference reference_point(const ReactorSourceConfig& c) {
    const double d = norm(c.center_mm);
    const auto ball = ball_integral(d, c.vertex_radius_mm);
    const auto fv = ball_integral(d, 650);
    const double volume_fraction = std::pow(650/c.vertex_radius_mm, 3);
    return {ball.weight, volume_fraction*fv.weight/ball.weight, 0, 0,
            scaled(c.center_mm, ball.longitudinal_moment/(d*ball.weight)), c.center_mm};
}
Reference reference_cylinder(const ReactorSourceConfig& c, int nr, int nphi, int nz) {
    // Independent source-coordinate basis obtained by projecting a reference
    // vector, rather than the production sampler's cross-product construction.
    const Vec3 a = scaled(c.axis, 1/norm(c.axis));
    const Vec3 helper = std::abs(a.z) < 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    Vec3 u = subtract(helper, scaled(a, dot(helper, a)));
    u = scaled(u, 1/norm(u));
    const Vec3 v{a.y*u.z-a.z*u.y, a.z*u.x-a.x*u.z, a.x*u.y-a.y*u.x};
    Reference sum;
    // Radial midpoint integration uses density 2r/Rc^2 (not inverse-CDF samples).
    // z and phi midpoint integration each have constant density.
    for (int ir = 0; ir < nr; ++ir) {
        const double radial = c.radius_mm*(static_cast<double>(ir)+0.5)/nr;
        const double measure = 2*radial/(c.radius_mm*static_cast<double>(nr)*nphi*nz);
        for (int ip = 0; ip < nphi; ++ip) {
            const double phi = 2*std::numbers::pi*(static_cast<double>(ip)+0.5)/nphi;
            const Vec3 radial_offset = add(scaled(u, radial*std::cos(phi)), scaled(v, radial*std::sin(phi)));
            for (int iz = 0; iz < nz; ++iz) {
                const double axial = c.height_mm*((static_cast<double>(iz)+0.5)/nz-0.5);
                const Vec3 s = add(c.center_mm, add(radial_offset, scaled(a, axial)));
                const double d = norm(s);
                const auto ball = ball_integral(d, c.vertex_radius_mm);
                const double weight = measure*ball.weight;
                sum.weight += weight;
                sum.emission = add(sum.emission, scaled(s, weight));
                sum.vertex = add(sum.vertex, scaled(s, measure*ball.longitudinal_moment/d));
                sum.fv += measure*std::pow(650/c.vertex_radius_mm, 3)*ball_integral(d, 650).weight;
                sum.axial += weight*axial;
                sum.radial2 += weight*radial*radial;
            }
        }
    }
    sum.emission = scaled(sum.emission, 1/sum.weight);
    sum.vertex = scaled(sum.vertex, 1/sum.weight);
    sum.fv /= sum.weight;
    sum.axial /= sum.weight;
    sum.radial2 /= sum.weight;
    return sum;
}
void compare(const Stats& stats, const Reference& expected, const std::string& label,
             double quadrature_slack = 0) {
    const std::array vx{expected.vertex.x, expected.vertex.y, expected.vertex.z};
    const std::array sx{expected.emission.x, expected.emission.y, expected.emission.z};
    for (std::size_t j = 0; j < 3; ++j) {
        stats.vertex[j].agrees(vx[j], label+" weighted vertex mean "+std::to_string(j), 1e-8+quadrature_slack);
        stats.emission[j].agrees(sx[j], label+" weighted emission mean "+std::to_string(j), 1e-8+quadrature_slack);
    }
    stats.fv.agrees(expected.fv, label+" integrated FV650 fraction", 1e-9+quadrature_slack/1000);
    if (stats.axial.n > 0) {
        stats.axial.agrees(expected.axial, label+" weighted axial source mean", 1e-8+quadrature_slack);
        stats.radial2.agrees(expected.radial2, label+" weighted source disk second moment", 100*quadrature_slack);
    }
}

void validation() {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    ReactorSourceConfig c;
    for (double radius : {0.0, -1.0, nan, inf}) {
        c.vertex_radius_mm = radius;
        rejects([&] { (void)ReactorSource(c); }, "positive finite vertex radius required for every model");
    }
    c = {};
    c.model = "unknown";
    rejects([&] { (void)ReactorSource(c); }, "unknown source model rejected");
    for (const auto& model : {"parallel", "cylinder"}) {
        c = {};
        c.model = model;
        for (const Vec3 bad : {Vec3{}, Vec3{nan, 1, 0}, Vec3{0, inf, 0},
                               Vec3{std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), 0}}) {
            c.beam_direction = bad;
            c.axis = bad;
            rejects([&] { (void)ReactorSource(c); }, "finite positive direction norm required");
        }
        for (const Vec3 good : {Vec3{3, 4, 12}, Vec3{1e300, -2e300, 3e300},
                                Vec3{1e-300, -2e-300, 3e-300},
                                Vec3{std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::denorm_min(), 0}}) {
            c.beam_direction = good;
            c.axis = good;
            const ReactorSource source(c);
            close(norm(c.model == "parallel" ? source.config().beam_direction : source.config().axis),
                  1, "hypot robust direction normalization", 5e-16);
        }
    }
    for (const auto& model : {"point", "cylinder"}) {
        c = {};
        c.model = model;
        for (const Vec3 bad : {Vec3{}, Vec3{800, 0, 0}, Vec3{nan, 0, 0}, Vec3{0, inf, 0}}) {
            c.center_mm = bad;
            rejects([&] { (void)ReactorSource(c); }, "finite separated source center required");
        }
    }
    c = {};
    c.model = "cylinder";
    for (double bad : {0.0, -1.0, nan, inf}) {
        c.radius_mm = bad;
        rejects([&] { (void)ReactorSource(c); }, "positive finite cylinder radius required");
        c.radius_mm = 1850;
        c.height_mm = bad;
        rejects([&] { (void)ReactorSource(c); }, "positive finite cylinder height required");
        c.height_mm = 4200;
    }
    c.center_mm = {std::hypot(c.radius_mm, c.height_mm/2)+c.vertex_radius_mm, 0, 0};
    rejects([&] { (void)ReactorSource(c); }, "touching conservative bounding spheres rejected");
    c = {};
    // Parameters unused by the selected model must not be accidentally validated.
    c.center_mm = {nan, 0, 0}; c.axis = {}; c.beam_direction = {};
    c.radius_mm = -1; c.height_mm = inf;
    (void)ReactorSource(c);
    c.model = "parallel"; c.beam_direction = {1, 0, 0};
    (void)ReactorSource(c);
    c.model = "point"; c.center_mm = {-43200, 0, 0}; c.beam_direction = {};
    (void)ReactorSource(c);
    for (const auto& model : {"isotropic", "parallel", "point", "cylinder"}) {
        c = {}; c.model = model;
        const ReactorSource source(c);
        rejects([&] { (void)source.sample({}); }, "empty RNG callback rejected");
        const std::size_t schedule = c.model == "point" ? 4 : (c.model == "cylinder" ? 7 : 5);
        for (double bad : {-0.1, 1.0, inf, nan}) {
            for (std::size_t position = 0; position < schedule; ++position) {
                Sequence seq; seq.values.assign(schedule, 0.25); seq.values[position] = bad;
                rejects([&] { (void)source.sample(seq.uniform); }, "RNG domain checked on every consumed draw");
            }
        }
    }
}
void reproducibility_and_endpoints() {
    ReactorSourceConfig c;
    Sequence iso;
    iso.values = {0.125, 0.75, 0.25, 0.25, 0.5};
    const auto s = ReactorSource(c).sample(iso.uniform);
    close_vec(s.vertex_mm, {0, 400*std::sqrt(0.75), 200}, "historical radius z phi draw order", 1e-12);
    close_vec(s.neutrino_direction, {-std::sqrt(0.75), 0, -0.5}, "historical nu z phi draw order", 1e-15);
    check(iso.index == 5 && s.attempts == 1 && !s.has_emission, "isotropic uses exactly five uniforms");
    c.model = "parallel"; c.beam_direction = {3, 4, 0};
    Sequence parallel; parallel.values = iso.values;
    const auto p = ReactorSource(c).sample(parallel.uniform);
    close_vec(p.vertex_mm, s.vertex_mm, "parallel identical vertex and draw schedule", 0);
    close_vec(p.neutrino_direction, {0.6, 0.8, 0}, "parallel fixed normalized beam", 0);
    check(parallel.index == 5 && p.attempts == 1 && !p.has_emission, "parallel consumes both old angular uniforms");
    for (const auto& model : {"isotropic", "parallel", "point", "cylinder"}) {
        c = {}; c.model = model;
        Sequence zero; zero.values.assign(7, 0);
        const auto origin = ReactorSource(c).sample(zero.uniform);
        close_vec(origin.vertex_mm, {}, "zero radius endpoint", 0);
        close(norm(origin.neutrino_direction), 1, "zero angular endpoints unit direction", 1e-15);
        const double upper = std::nextafter(1.0, 0.0);
        Sequence edge; edge.values.assign(7, upper);
        if (c.model == "point") edge.values[3] = 0;
        if (c.model == "cylinder") edge.values[6] = 0;
        const auto near_edge = ReactorSource(c).sample(edge.uniform);
        close(norm(near_edge.vertex_mm), 800, "last representable uniform stays at ball edge", 2e-12);
        close(norm(near_edge.neutrino_direction), 1, "near-one endpoint unit direction", 2e-15);
    }
    // Script an actual reject followed by an accept. Both partners, not only
    // the vertex, MUST be redrawn; this also pins the cylinder proposal schedule.
    c = {}; c.model = "cylinder"; c.center_mm = {-6000, 0, 0};
    Sequence reject_accept;
    reject_accept.values = {0.125, 0.5, 0.0, 0.25, 0.25, 0.5, 0.99,
                           0.027, 0.75, 0.5, 0.64, 0.75, 0.75, 0.0};
    const auto retried = ReactorSource(c).sample(reject_accept.uniform);
    check(retried.attempts == 2 && reject_accept.index == 14, "whole pair redraw and counted attempts");
    close(norm(retried.vertex_mm), 240, "retry used new vertex", 1e-12);
    close_vec(retried.emission_mm, {-6000+1480, 0, 1050}, "retry used new emission", 1e-12);
    c.model = "point";
    Sequence point_retry; point_retry.values = {0, 0, 0, 0.99, 0.125, 0.5, 0, 0};
    const auto point = ReactorSource(c).sample(point_retry.uniform);
    check(point.attempts == 2 && point_retry.index == 8, "point retries whole vertex proposal");
    // A deliberately unhelpful caller RNG cannot trigger an infinite loop.
    std::uint64_t calls = 0;
    const std::function<double()> always_reject = [&] { ++calls; return 0.999999; };
    rejects([&] { (void)ReactorSource(c).sample(always_reject); }, "hard rejection cap");
    check(calls == 4*ReactorSource::maximum_attempts, "one million attempts exactly, no off-by-one");
    const ReactorSource independent(c);
    RNG a(42), b(42);
    for (int i = 0; i < 100; ++i) {
        const auto left = independent.sample(a.uniform);
        const auto right = independent.sample(b.uniform);
        close_vec(left.vertex_mm, right.vertex_mm, "no hidden RNG state", 0);
        check(left.attempts == right.attempts, "caller controls rejection stream");
    }
}
void monte_carlo_tests() {
    ReactorSourceConfig c;
    const auto isotropic = monte_carlo(ReactorSource(c), 1001);
    const double uniform_fv = std::pow(650.0/800, 3);
    for (std::size_t j = 0; j < 3; ++j) {
        isotropic.vertex[j].agrees(0, "uniform-ball vertex mean");
        isotropic.direction[j].agrees(0, "independent isotropic angular mean");
    }
    isotropic.r2.agrees(3*800.0*800/5, "uniform ball radial second moment");
    isotropic.fv.agrees(uniform_fv, "uniform ball FV fraction");
    c.model = "parallel"; c.beam_direction = {-3, 4, 12};
    const auto parallel = monte_carlo(ReactorSource(c), 1002);
    const std::array beam{-3.0/13, 4.0/13, 12.0/13};
    for (std::size_t j = 0; j < 3; ++j) {
        parallel.vertex[j].agrees(0, "parallel uniform vertex mean");
        close(parallel.direction[j].mean, beam[j], "parallel direction exact for every vertex");
    }
    parallel.r2.agrees(3*800.0*800/5, "parallel uniform radial second moment");
    parallel.fv.agrees(uniform_fv, "parallel uniform FV fraction");
    c = {}; c.model = "point";
    const ReactorSource point_source(c);
    close(point_source.minimum_baseline_mm(), 42400, "point minimum baseline", 0);
    const auto point = monte_carlo(point_source, 1003);
    const auto point_ref = reference_point(c);
    compare(point, point_ref, "default point");
    check(point.direction[0].mean > 0.999, "reactor at negative x produces positive incoming x");
    close(point_ref.vertex.x, -2*800.0*800/(5*43200), "point far-field leading analytic mean", 0.001);
    point.attempts.agrees(1/(42400.0*42400*point_ref.weight), "point geometric acceptance normalization");
    c.model = "cylinder";
    const ReactorSource cylinder_source(c);
    const double lower = 43200-std::hypot(1850, 2100)-800;
    close(cylinder_source.minimum_baseline_mm(), lower, "cylinder conservative minimum baseline", 0);
    const auto cylinder = monte_carlo(cylinder_source, 1004);
    const auto cylinder_ref = reference_cylinder(c, 48, 96, 48);
    compare(cylinder, cylinder_ref, "default cylinder", 0.05);
    cylinder.attempts.agrees(1/(lower*lower*cylinder_ref.weight), "cylinder geometric acceptance normalization", 1e-5);

    ReactorSourceConfig close_point_config;
    close_point_config.model = "point";
    close_point_config.center_mm = {-6000, 0, 0};
    const auto close_point = monte_carlo(ReactorSource(close_point_config), 1012);
    const auto close_point_reference = reference_point(close_point_config);
    compare(close_point, close_point_reference, "close point exact spherical integral");
    check(std::abs(close_point_reference.vertex.x + 2*800.0*800/(5*6000)) > 0.05,
          "close point reference includes corrections to far-field analytic mean");

    // At D=6000mm the source marginal tilt is large: closer emission points
    // are more likely to interact. Vertex-only retry around a fixed uniform
    // emission would have E[source_x]=center_x and must fail this regression.
    c.center_mm = {-6000, 0, 0};
    const auto coarse = reference_cylinder(c, 24, 48, 24);
    const auto expected = reference_cylinder(c, 48, 96, 48);
    close_vec(coarse.vertex, expected.vertex, "independent quadrature vertex convergence", 0.02);
    close_vec(coarse.emission, expected.emission, "independent quadrature source convergence", 0.8);
    close(coarse.fv, expected.fv, "independent quadrature FV convergence", 1e-5);
    const auto close_stats = monte_carlo(ReactorSource(c), 1005);
    compare(close_stats, expected, "close joint rejection", 0.8);
    check(expected.emission.x-c.center_mm.x > 200, "near-side source marginal is physically preferred");
    check(close_stats.emission[0].mean-c.center_mm.x > 150, "joint sampler does not preserve incorrect uniform emission marginal");
    const double lmin = ReactorSource(c).minimum_baseline_mm();
    close_stats.attempts.agrees(1/(lmin*lmin*expected.weight), "joint rejection acceptance normalization", 0.002);
    std::cout << "close-cylinder quadrature/sample: vertex_x=" << expected.vertex.x << '/' << close_stats.vertex[0].mean
              << " mm, emission_x=" << expected.emission.x << '/' << close_stats.emission[0].mean
              << " mm, FV650=" << expected.fv << '/' << close_stats.fv.mean << '\n';

    // Rotate the complete source geometry by cyclic permutations. Cylinder
    // basis choices need not rotate event-by-event, but the joint law must.
    auto rotated = c;
    for (int rotation = 1; rotation <= 2; ++rotation) {
        rotated.center_mm = cyclic(rotated.center_mm);
        rotated.axis = cyclic(rotated.axis);
        const auto reference = reference_cylinder(rotated, 48, 96, 48);
        Vec3 rotated_vertex = expected.vertex, rotated_emission = expected.emission;
        for (int j = 0; j < rotation; ++j) {
            rotated_vertex = cyclic(rotated_vertex);
            rotated_emission = cyclic(rotated_emission);
        }
        close_vec(reference.vertex, rotated_vertex, "quadrature rotation covariance of vertex", 1e-10);
        close_vec(reference.emission, rotated_emission, "quadrature rotation covariance of emission", 1e-8);
        close(reference.fv, expected.fv, "rotation preserves FV fraction", 1e-12);
        const auto stats = monte_carlo(ReactorSource(rotated), static_cast<std::uint64_t>(1005+rotation));
        compare(stats, reference, "rotated close cylinder", 0.8);
        const std::size_t incoming_axis = static_cast<std::size_t>(rotation);
        check(stats.direction[incoming_axis].mean > 0.95, "rotated incoming direction sign");
    }
    // A genuinely oblique cylinder axis (not a coordinate permutation) checks
    // the arbitrary-axis volume sampler and against independent quadrature.
    c.axis = {1, 2, 3};
    const auto oblique = monte_carlo(ReactorSource(c), 1008);
    compare(oblique, reference_cylinder(c, 48, 96, 48), "oblique close cylinder", 0.8);

    // Shrinking cylinder -> point (strictly positive dimensions), and far
    // sources -> independent uniform vertex/source distributions.
    c = {}; c.model = "cylinder"; c.radius_mm = 1e-6; c.height_mm = 2e-6;
    const auto tiny = monte_carlo(ReactorSource(c), 1009);
    compare(tiny, reference_point(c), "shrinking cylinder point limit", 1e-6);
    c = {}; c.model = "point"; c.center_mm = {-1e9, 0, 0};
    const auto far_point = monte_carlo(ReactorSource(c), 1010);
    compare(far_point, reference_point(c), "far point uniform limit");
    far_point.r2.agrees(3*800.0*800/5, "far point radial distribution tends to uniform ball");
    close(far_point.direction[0].mean, 1, "far point collimation", 1e-12);
    c.model = "cylinder";
    const auto far_cylinder = monte_carlo(ReactorSource(c), 1011);
    compare(far_cylinder, reference_cylinder(c, 48, 96, 48), "far cylinder uniform limit", 0.05);
    far_cylinder.radial2.agrees(1850.0*1850/2, "far source disk is uniform in area");
    far_cylinder.axial.agrees(0, "far source height is uniform and centered");
}
} // namespace

int main() {
    try {
        validation();
        reproducibility_and_endpoints();
        monte_carlo_tests();
        std::cout << "reactor source passed: validation, RNG schedule/endpoints, normalized directions, joint inverse-square sampling, quadrature, rotations, limits, and rejection cap\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
