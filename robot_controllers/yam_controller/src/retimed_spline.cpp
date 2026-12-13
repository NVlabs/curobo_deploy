// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/retimed_spline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace yam {
namespace {
constexpr double kNs = 1e9;
constexpr double kNodes[6] = {
    .0337652428984240, .169395306766868, .380690406958402,
    .619309593041598, .830604693233132, .966234757101576};
constexpr double kWeights[6] = {
    .0856622461895852, .180380786524069, .233956967286346,
    .233956967286346, .180380786524069, .0856622461895852};
using Polynomial = std::array<double, 10>;

double choose(int n, int k) {
    double value = 1;
    for (int i = 1; i <= k; ++i) value *= static_cast<double>(n-i+1) / i;
    return value;
}

Polynomial product(const Polynomial& a, const Polynomial& b) {
    Polynomial result{};
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; i+j < a.size(); ++j) result[i+j] += a[i]*b[j];
    return result;
}

// Convert a cubic (or derivative) in span-local r to a polynomial in u on
// the admission interval [left,right]. Derivatives are with respect to s.
Polynomial localPolynomial(const std::array<double, 4>& c, int derivative,
                           double spans, double r, double width) {
    Polynomial result{};
    for (int p = derivative; p < 4; ++p) {
        double factor = c[static_cast<std::size_t>(p)] * std::pow(spans, derivative);
        for (int d = 0; d < derivative; ++d) factor *= p-d;
        const int degree = p-derivative;
        for (int i = 0; i <= degree; ++i) {
            result[static_cast<std::size_t>(i)] += factor * choose(degree,i) *
                std::pow(r,degree-i) * std::pow(width,i);
        }
    }
    return result;
}

std::array<double, 2> bounds(const Polynomial& p, int degree) {
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (int k = 0; k <= degree; ++k) {
        double bernstein = 0;
        for (int i = 0; i <= k; ++i) {
            bernstein += p[static_cast<std::size_t>(i)] * choose(k,i) / choose(degree,i);
        }
        low = std::min(low,bernstein);
        high = std::max(high,bernstein);
    }
    return {low,high};
}

bool within(const Polynomial& p, int degree, double low, double high) {
    const auto b = bounds(p,degree);
    return std::isfinite(b[0]) && std::isfinite(b[1]) && b[0] >= low-1e-8 && b[1] <= high+1e-8;
}

bool checkLimits(const RetimedSplineTrajectory& trajectory, const ControllerConfig& config) {
    // Split at every spatial/timing polynomial boundary; subdivisions tighten
    // Bernstein bounds without replacing them with a sampled limit check.
    double left = 0;
    while (left < 1.0) {
        const auto segment = std::min(trajectory.spans-1,
            static_cast<std::size_t>((left+1e-12)*static_cast<double>(trajectory.spans)));
        const auto timing_span = std::min(std::size_t{28},
            static_cast<std::size_t>((left+1e-12)*29));
        const double right = std::min(static_cast<double>(segment+1)/static_cast<double>(trajectory.spans),
                                     static_cast<double>(timing_span+1)/29);
        for (int subdivision = 0; subdivision < 8; ++subdivision) {
            const double a = left+(right-left)*subdivision/8;
            const double b = left+(right-left)*(subdivision+1)/8;
            const double timing_local = a*29-static_cast<double>(timing_span);
            const auto x = localPolynomial(trajectory.timing[timing_span],0,29,timing_local,(b-a)*29);
            const auto xs = localPolynomial(trajectory.timing[timing_span],1,29,timing_local,(b-a)*29);
            const auto xss = localPolynomial(trajectory.timing[timing_span],2,29,timing_local,(b-a)*29);
            for (std::size_t j = 0; j < kArmDof; ++j) {
                std::array<double,4> c{};
                for (std::size_t p = 0; p < 4; ++p) c[p] = trajectory.spatial[segment][p][j];
                const double spans = static_cast<double>(trajectory.spans);
                const double spatial_local = a*spans-static_cast<double>(segment);
                const auto q = localPolynomial(c,0,spans,spatial_local,(b-a)*spans);
                const auto qs = localPolynomial(c,1,spans,spatial_local,(b-a)*spans);
                const auto qss = localPolynomial(c,2,spans,spatial_local,(b-a)*spans);
                const auto qsss = localPolynomial(c,3,spans,spatial_local,(b-a)*spans);
                auto v2 = product(product(qs,qs),x);
                auto acc = product(qss,x);
                const auto acc2 = product(qs,xs);
                auto jerk = product(qsss,x);
                const auto jerk2 = product(qss,xs), jerk3 = product(qs,xss);
                for (std::size_t p = 0; p < acc.size(); ++p) {
                    acc[p] += .5*acc2[p];
                    jerk[p] += 1.5*jerk2[p]+.5*jerk3[p];
                }
                auto j2 = product(product(jerk,jerk),x);
                const double alpha = trajectory.speed_scale;
                for (std::size_t p = 0; p < acc.size(); ++p) {
                    v2[p] *= alpha*alpha;
                    acc[p] *= alpha*alpha;
                    j2[p] *= std::pow(alpha,6);
                }
                const auto& limit = config.limits[j];
                if (!within(q,3,limit.soft_min,limit.soft_max) ||
                    !within(v2,7,-std::numeric_limits<double>::infinity(),limit.max_velocity*limit.max_velocity) ||
                    !within(acc,4,-limit.max_acceleration,limit.max_acceleration) ||
                    !within(j2,9,-std::numeric_limits<double>::infinity(),limit.max_jerk*limit.max_jerk)) return false;
            }
        }
        left = right;
    }
    return true;
}

void buildTiming(const RetimedSplineCommandV2& command, RetimedSplineTrajectory& trajectory) {
    // Cox-de Boor recurrence on each of the 29 clamped cubic spans. Polynomial
    // coefficients use normalized local r, avoiding large global powers.
    std::array<double,36> knots{};
    for (std::size_t i = 0; i < knots.size(); ++i) {
        knots[i] = i < 4 ? 0 : (i >= 32 ? 1 : static_cast<double>(i-3)/29);
    }
    for (std::size_t span = 0; span < 29; ++span) {
        std::array<std::array<double,4>,35> basis{};
        basis[span+3][0] = 1;
        const double left = static_cast<double>(span)/29, width = 1.0/29;
        for (std::size_t degree = 1; degree <= 3; ++degree) {
            std::array<std::array<double,4>,35> next{};
            for (std::size_t i = 0; i < 35-degree; ++i) {
                const double a = knots[i+degree]-knots[i];
                const double b = knots[i+degree+1]-knots[i+1];
                for (std::size_t p = 0; p < degree; ++p) {
                    if (a > 0) {
                        next[i][p] += basis[i][p]*(left-knots[i])/a;
                        next[i][p+1] += basis[i][p]*width/a;
                    }
                    if (b > 0) {
                        next[i][p] += basis[i+1][p]*(knots[i+degree+1]-left)/b;
                        next[i][p+1] -= basis[i+1][p]*width/b;
                    }
                }
            }
            basis = next;
        }
        for (std::size_t i = 0; i < kTimingControls; ++i)
            for (std::size_t p = 0; p < 4; ++p)
                trajectory.timing[span][p] += basis[i][p]*command.timing_controls[i];
    }
}
}  // namespace

double RetimedSplineTrajectory::durationS() const noexcept { return stationary ? 0 : time.back()/speed_scale; }

std::array<double,3> RetimedSplineTrajectory::timingAt(double s) const noexcept {
    const auto span = std::min(std::size_t{28},static_cast<std::size_t>(std::clamp(s,0.0,1.0)*29));
    const double r = s*29-static_cast<double>(span);
    const auto& c = timing[span];
    return {((c[3]*r+c[2])*r+c[1])*r+c[0],
            ((3*c[3]*r+2*c[2])*r+c[1])*29, (6*c[3]*r+2*c[2])*29*29};
}

double RetimedSplineTrajectory::integrate(double left, double right) const noexcept {
    double integral = 0;
    for (std::size_t k = 0; k < 6; ++k)
        integral += kWeights[k]/std::sqrt(timingAt(left+(right-left)*kNodes[k])[0]);
    return (right-left)*integral;
}

double RetimedSplineTrajectory::parameter(double elapsed_s) const noexcept {
    if (elapsed_s <= 0 || stationary) return 0;
    const double target = elapsed_s*speed_scale;
    if (target >= time.back()) return 1;
    std::size_t lo = 0, hi = kTimeIntervals;
    while (lo < hi) {
        const auto mid = (lo+hi+1)/2;
        if (time[mid] <= target) lo = mid; else hi = mid-1;
    }
    const double left = static_cast<double>(lo)/kTimeIntervals;
    const double right = static_cast<double>(lo+1)/kTimeIntervals;
    double s = left+(right-left)*(target-time[lo])/(time[lo+1]-time[lo]);
    for (int iteration = 0; iteration < 5; ++iteration) {
        s = std::clamp(s-(time[lo]+integrate(left,s)-target)*std::sqrt(timingAt(s)[0]),left,right);
    }
    return s;
}

KinematicState RetimedSplineTrajectory::evaluateSeconds(double elapsed_s) const noexcept {
    KinematicState state;
    if (spans == 0) return state;
    const double s = parameter(elapsed_s), coordinate = s*static_cast<double>(spans);
    const auto segment = std::min(spans-1,static_cast<std::size_t>(coordinate));
    const double r = coordinate-static_cast<double>(segment);
    const auto x = timingAt(s);
    const double speed = std::sqrt(x[0])*speed_scale, factor = static_cast<double>(spans);
    for (std::size_t j = 0; j < kArmDof; ++j) {
        const auto& c = spatial[segment];
        state.position[j] = ((c[3][j]*r+c[2][j])*r+c[1][j])*r+c[0][j];
        if (elapsed_s < 0 || elapsed_s > durationS() || stationary) continue;
        const double qs = ((3*c[3][j]*r+2*c[2][j])*r+c[1][j])*factor;
        const double qss = (6*c[3][j]*r+2*c[2][j])*factor*factor;
        state.velocity[j] = qs*speed;
        state.acceleration[j] = (qss*x[0]+.5*qs*x[1])*speed_scale*speed_scale;
    }
    state.position[6] = gripper_position;
    return state;
}

JointVector RetimedSplineTrajectory::jerkSeconds(double elapsed_s) const noexcept {
    JointVector jerk{};
    if (spans == 0 || stationary || elapsed_s < 0 || elapsed_s > durationS()) return jerk;
    const double s = parameter(elapsed_s), coordinate = s*static_cast<double>(spans);
    const auto segment = std::min(spans-1,static_cast<std::size_t>(coordinate));
    const double r = coordinate-static_cast<double>(segment), factor = static_cast<double>(spans);
    const auto x = timingAt(s);
    for (std::size_t j = 0; j < kArmDof; ++j) {
        const auto& c = spatial[segment];
        const double qs = ((3*c[3][j]*r+2*c[2][j])*r+c[1][j])*factor;
        const double qss = (6*c[3][j]*r+2*c[2][j])*factor*factor;
        const double qsss = 6*c[3][j]*factor*factor*factor;
        jerk[j] = std::sqrt(x[0])*(qsss*x[0]+1.5*qss*x[1]+.5*qs*x[2])*std::pow(speed_scale,3);
    }
    return jerk;
}

KinematicState RetimedSplineTrajectory::evaluateAt(std::uint64_t now_ns) const noexcept {
    const double elapsed = now_ns >= start_monotonic_ns ? static_cast<double>(now_ns-start_monotonic_ns)/kNs
                                                       : -static_cast<double>(start_monotonic_ns-now_ns)/kNs;
    return evaluateSeconds(elapsed);
}

RetimedSplineBuildResult buildRetimedSpline(const RetimedSplineCommandV2& command,
                                          const KinematicState& held, const ControllerConfig& config) {
    RetimedSplineBuildResult result;
    const auto reject = [&](const char* message) { result.message = message; return result; };
    if (command.abi_version != kAbiVersion || command.num_joints != kArmDof ||
        command.format_version != 1 || command.reserved != 0 || command.num_timing_controls != kTimingControls ||
        command.num_spatial_controls < 7 || command.num_spatial_controls > kMaxSpatialControls)
        return reject("retimed spline format or control count mismatch");
    if (!std::isfinite(command.speed_scale) || command.speed_scale <= 0 || command.speed_scale > 1 ||
        !std::isfinite(command.payload_mass_kg) || command.payload_mass_kg < config.payload_min_kg ||
        command.payload_mass_kg > config.payload_max_kg || !std::isfinite(command.gripper_position))
        return reject("invalid retimed spline speed, payload, or gripper hold");
    for (double x : command.timing_controls)
        if (!std::isfinite(x) || x <= 0) return reject("timing controls must be finite and strictly positive");
    const auto& grip_limit = config.limits[6];
    if (!std::isfinite(held.position[6]) || std::abs(command.gripper_position-held.position[6]) > 1e-6 ||
        command.gripper_position < grip_limit.soft_min || command.gripper_position > grip_limit.soft_max)
        return reject("gripper hold does not match the held reference or limits");
    auto& trajectory = result.trajectory;
    trajectory.spans = command.num_spatial_controls-3;
    trajectory.start_monotonic_ns = command.start_monotonic_ns;
    trajectory.speed_scale = command.speed_scale;
    trajectory.gripper_position = command.gripper_position;
    trajectory.stationary = true;
    for (std::size_t j = 0; j < kArmDof; ++j) {
        if (!std::isfinite(held.position[j]) || !std::isfinite(held.velocity[j]) ||
            !std::isfinite(held.acceleration[j]) || std::abs(held.velocity[j]) > 1e-6 ||
            std::abs(held.acceleration[j]) > 1e-6 ||
            std::abs(command.spatial_controls[0][j]-held.position[j]) > 2e-6)
            return reject("retimed spline requires the held command reference for the arm start");
        for (std::size_t k = 0; k < command.num_spatial_controls; ++k) {
            const double q = command.spatial_controls[k][j];
            if (!std::isfinite(q)) return reject("spatial controls must be finite");
            trajectory.stationary &= std::abs(q-command.spatial_controls[0][j]) <= 1e-12;
            if ((k < 4 && std::abs(q-command.spatial_controls[0][j]) > 1e-9) ||
                (k >= command.num_spatial_controls-3 &&
                 std::abs(q-command.spatial_controls[command.num_spatial_controls-1][j]) > 1e-9))
                return reject("retimed spline must have rest boundary controls");
        }
    }
    for (std::size_t segment = 0; segment < trajectory.spans; ++segment) {
        for (std::size_t j = 0; j < kArmDof; ++j) {
            const double a = command.spatial_controls[segment][j];
            const double b = command.spatial_controls[segment+1][j]-a;
            const double c = command.spatial_controls[segment+2][j]-a;
            const double d = command.spatial_controls[segment+3][j]-a;
            trajectory.spatial[segment][0][j] = a+(4*b+c)/6;
            trajectory.spatial[segment][1][j] = c/2;
            trajectory.spatial[segment][2][j] = (-2*b+c)/2;
            trajectory.spatial[segment][3][j] = (3*b-3*c+d)/6;
        }
    }
    buildTiming(command,trajectory);
    for (std::size_t i = 0; i < RetimedSplineTrajectory::kTimeIntervals; ++i) {
        trajectory.time[i+1] = trajectory.time[i]+trajectory.integrate(
            static_cast<double>(i)/RetimedSplineTrajectory::kTimeIntervals,
            static_cast<double>(i+1)/RetimedSplineTrajectory::kTimeIntervals);
        if (!std::isfinite(trajectory.time[i+1]) || trajectory.time[i+1] <= trajectory.time[i])
            return reject("retimed time map is nonfinite or nonmonotone");
    }
    const double duration = trajectory.durationS();
    if (command.valid_until_monotonic_ns <= command.start_monotonic_ns || !std::isfinite(duration) ||
        duration > static_cast<double>(command.valid_until_monotonic_ns-command.start_monotonic_ns)/kNs)
        return reject("command validity does not cover the scaled spline duration");
    if (!checkLimits(trajectory,config)) return reject("retimed spline exceeds continuous controller limits");
    result.ok = true;
    return result;
}
}  // namespace yam
