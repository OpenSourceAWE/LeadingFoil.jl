// SPDX-FileCopyrightText: 2026 Bart van de Lint
// SPDX-FileCopyrightText: 2022 Oriol Cayon, TU Delft
// SPDX-FileCopyrightText: 2024 Oriol Cayon, Jelle Poland, TU Delft
// SPDX-License-Identifier: LGPL-3.0-only AND MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

#include "profile.hpp"

namespace leadingfoil {

namespace {

struct Point {
    double x, y;
};

Point operator+(Point a, Point b) { return {a.x + b.x, a.y + b.y}; }
Point operator-(Point a, Point b) { return {a.x - b.x, a.y - b.y}; }
Point operator*(double factor, Point point) { return {factor * point.x, factor * point.y}; }

constexpr Point TRAILING_EDGE{1, 0};

using Bezier = std::array<Point, 4>; ///< the control points of a cubic Bézier curve

/// The point of a curve at the fraction `s` of its parameter.
Point point_at(const Bezier &curve, double s) {
    double rest = 1 - s;
    return rest * rest * rest * curve[0] + 3 * rest * rest * s * curve[1] +
           3 * rest * s * s * curve[2] + s * s * s * curve[3];
}

/// The straight line between two points as a curve.
Bezier straight(Point start, Point stop) {
    return {start, start + 0.33 * (stop - start), start + 0.66 * (stop - start), stop};
}

/// The point of the tube at `angle` [rad] round it from its leading edge.
Point tube_point(double radius, double angle) {
    return {radius * (1 - std::cos(angle)), radius * std::sin(angle)};
}

/// The highest of 99 evenly spaced points of the cubic from `start`, with `slope` there, to `stop`,
/// level there; `stop` itself is left out.
double hermite_peak(Point start, double slope, Point stop) {
    double peak = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < 99; i++) {
        double s = i / 99.0;
        peak = std::max(peak, (2 * s * s * s - 3 * s * s + 1) * start.y +
                                  (s * s * s - 2 * s * s + s) * (stop.x - start.x) * slope +
                                  (3 * s * s - 2 * s * s * s) * stop.y);
    }
    return peak;
}

double round_to_4_decimals(double value) { return std::nearbyint(value * 1e4) / 1e4; }

/// The angle [rad] round the tube at which the upper canopy leaves it: 10 degrees before the first
/// whole degree from which a cubic tangent to the tube reaches `camber_peak` without rising above
/// it, both heights rounded to four decimals.
double seam_angle(double radius, Point camber_peak) {
    const double highest = round_to_4_decimals(camber_peak.y);
    for (int degrees = 1; degrees < 90; degrees++) {
        double angle = degrees * DEGREE;
        double peak = hermite_peak(tube_point(radius, angle), 1 / std::tan(angle), camber_peak);
        if (round_to_4_decimals(peak) <= highest) return (degrees - 10) * DEGREE;
    }
    return 80 * DEGREE;
}

/// The canopy from the tube to the highest point of its camber.
Bezier front_canopy(const leadingfoil_profile &profile) {
    double radius = profile.t / 2, phi = profile.phi;
    Point camber_peak{profile.eta, profile.kappa};
    if (profile.kappa > radius) {
        double angle = seam_angle(radius, camber_peak);
        Point seam = tube_point(radius, angle);
        Point tangent_end{seam.x + (profile.kappa - seam.y) * std::tan(angle), profile.kappa};
        return {seam, (1 - phi) * seam + phi * tangent_end,
                tangent_end + (1 - phi) * (camber_peak - tangent_end), camber_peak};
    }
    if (profile.kappa == radius) return straight({radius, radius}, camber_peak);
    Point seam = tube_point(radius, std::numbers::pi / 2 + std::asin(radius / (1 - radius)));
    return straight(seam, seam + (4 * radius - seam.x) / (1 - seam.x) * (TRAILING_EDGE - seam));
}

/// The canopy from `camber_peak`, the highest point of its camber, to the trailing edge.
Bezier rear_canopy(const leadingfoil_profile &profile, Point camber_peak) {
    Point control = camber_peak + profile.lambda * (TRAILING_EDGE - camber_peak);
    if (profile.kappa >= profile.t / 2) control.y = camber_peak.y;
    double reach = 0.2 * std::hypot(1 - control.x, control.y);
    double reflex = profile.delta * DEGREE + std::atan2(control.y, 1 - control.x);
    return {camber_peak, control, {1 - reach * std::cos(reflex), reach * std::sin(reflex)},
            TRAILING_EDGE};
}

/// How many points the canopy has behind its highest one where the tube has `n`.
int rear_points(int n) { return static_cast<int>(std::nearbyint(1.25 * n)) - 1; }

} // namespace

} // namespace leadingfoil

using namespace leadingfoil;

int leadingfoil_canopy_points(int n) { return n + rear_points(n); }

int leadingfoil_shape(const leadingfoil_profile *profile, int n, double *tube_x, double *tube_y,
                      double *canopy_x, double *canopy_y) {
    if (!is_valid(*profile) || n < 2) return LEADINGFOIL_INVALID_ARGUMENT;
    const Bezier front = front_canopy(*profile), rear = rear_canopy(*profile, front.back());

    const double radius = profile->t / 2;
    for (int i = 0; i < n; i++) {
        const double angle = 2 * std::numbers::pi * i / (n - 1);
        tube_x[i] = radius + radius * std::cos(angle);
        tube_y[i] = radius * std::sin(angle);
    }
    const int behind = rear_points(n);
    for (int i = 0; i < n + behind; i++) {
        const Point point = i < n ? point_at(front, i / (n - 1.0))
                                  : point_at(rear, (i - n + 1) / static_cast<double>(behind));
        canopy_x[i] = point.x;
        canopy_y[i] = point.y;
    }
    return LEADINGFOIL_OK;
}
