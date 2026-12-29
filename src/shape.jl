# SPDX-FileCopyrightText: 2026 Bart van de Lint
# SPDX-FileCopyrightText: 2022 Oriol Cayon, TU Delft
# SPDX-FileCopyrightText: 2024 Oriol Cayon, Jelle Poland, TU Delft
# SPDX-License-Identifier: LGPL-3.0-only AND MIT

"""
    cubic_bezier(p0, p1, p2, p3, n) -> Matrix

`n` points, one per row, of the cubic Bézier curve with control points `p0` to `p3`,
evenly spaced in its parameter.
"""
function cubic_bezier(p0, p1, p2, p3, n)
    points = zeros(promote_type(eltype(p0), eltype(p3), Float64), n, 2)
    for (i, s) in enumerate(range(0, 1, n))
        points[i, :] = (1 - s)^3 * p0 + 3(1 - s)^2 * s * p1 + 3(1 - s) * s^2 * p2 + s^3 * p3
    end
    return points
end

"""
    hermite_peak(x1, y1, slope1, x2, y2; n=100)

Highest of `n - 1` evenly spaced points of the cubic from `(x1, y1)` to `(x2, y2)` with
`slope1` at its start and zero slope at its end, the end point left out.
"""
function hermite_peak(x1, y1, slope1, x2, y2; n = 100)
    span = x2 - x1
    return maximum(range(0, 1, n)[1:(end - 1)]) do s
        (2s^3 - 3s^2 + 1) * y1 + (s^3 - 2s^2 + s) * span * slope1 + (3s^2 - 2s^3) * y2
    end
end

"""
    tube_point(radius, angle) -> [x, y]

Point of the tube at `angle` [deg] round it from its leading edge.
"""
tube_point(radius, angle) = [radius * (1 - cosd(angle)), radius * sind(angle)]

"""
    straight_controls(start, stop)

The two inner control points of a cubic Bézier curve straight from `start` to `stop`.
"""
straight_controls(start, stop) =
    (start + 0.33 * (stop - start), start + 0.66 * (stop - start))

"""
    seam_angle(t, eta, kappa) -> angle [deg]

Angle round the tube, from its leading edge, at which the upper canopy leaves it: 10°
before the first whole degree from which a cubic tangent to the tube reaches the point of
maximum camber without rising above it, both heights rounded to four decimals.
"""
function seam_angle(t, eta, kappa)
    radius = t / 2
    for angle in 1:89
        peak = hermite_peak(tube_point(radius, angle)..., cotd(angle), eta, kappa)
        round(peak; digits = 4) <= round(kappa; digits = 4) && return angle - 10
    end
    return 80
end

"""
    profile_coordinates(profile; n=80) -> (; tube, canopy)

Chord-relative coordinates of `profile`, leading edge at the origin and trailing edge at
`(1, 0)`, one point per row: the `tube` circle in `n` points and the single-skin `canopy`
from where it leaves the tube to the trailing edge, by the profile generator of Masure's
MSc thesis (TU Delft, 2025).
"""
function profile_coordinates(profile::LEIProfile; n = 80)
    (; t, eta, kappa, delta, lambda, phi) = profile
    radius = t / 2
    trailing_edge = [1.0, 0.0]
    if kappa > radius
        angle = seam_angle(t, eta, kappa)
        seam = tube_point(radius, angle)
        camber_peak = [eta, kappa]
        tangent_end = [seam[1] + (kappa - seam[2]) * tand(angle), kappa]
        front = ((1 - phi) * seam + phi * tangent_end,
            [tangent_end[1] + (1 - phi) * (eta - tangent_end[1]), kappa])
        rear_control = [eta + lambda * (1 - eta), kappa]
    elseif kappa == radius
        seam = tube_point(radius, 90)
        camber_peak = [eta, kappa]
        front = straight_controls(seam, camber_peak)
        rear_control = [eta + lambda * (1 - eta), kappa]
    else
        seam = tube_point(radius, 90 + asind(radius / (1 - radius)))
        camber_peak = seam + (4radius - seam[1]) / (1 - seam[1]) * (trailing_edge - seam)
        front = straight_controls(seam, camber_peak)
        rear_control = camber_peak + lambda * (trailing_edge - camber_peak)
    end
    reach = 0.2 * hypot((trailing_edge - rear_control)...)
    reflex = delta + atand(rear_control[2], 1 - rear_control[1])
    trailing_control = [1 - reach * cosd(reflex), reach * sind(reflex)]
    canopy = [cubic_bezier(seam, front..., camber_peak, n)
              cubic_bezier(camber_peak, rear_control, trailing_control, trailing_edge,
                  round(Int, 1.25n))[2:end, :]]
    tube = [radius .+ radius .* cospi.(range(0, 2, n)) radius .* sinpi.(range(0, 2, n))]
    return (; tube, canopy)
end
