"""
    LEIProfile(; t, eta, kappa, delta, lambda, phi=0.65)

Shape of a leading-edge-inflatable kite profile in the parameters of Masure's profile
generator, all relative to the chord except `delta`.
"""
Base.@kwdef struct LEIProfile{T <: Real}
    "tube diameter [-]"
    t::T
    "chordwise position of maximum camber [-]"
    eta::T
    "height of maximum camber [-]"
    kappa::T
    "trailing-edge reflex angle [deg]"
    delta::T
    "camber tension [-]"
    lambda::T
    "leading-edge tension [-]"
    phi::T = 0.65
end

function LEIProfile(t, eta, kappa, delta, lambda, phi)
    LEIProfile(promote(t, eta, kappa, delta, lambda, phi)...)
end

"""
    TRAINED_RANGE

Bounds of the CFD data the network was trained on, and the distance past each bound at
which the out-of-data penalty reaches one. `kappa` is also bounded by `t/2` and `2.5t`.
"""
const TRAINED_RANGE = (
    t = (low = 0.03, high = 0.12, width = 0.01),
    eta = (low = 0.08, high = 0.4, width = 0.03),
    kappa = (low = 0.04, high = 0.16, width = 0.01),
    delta = (low = -8.0, high = 0.0, width = 1.5),
    lambda = (low = 0.1, high = 0.4, width = 0.05),
    phi = (low = 0.65, high = 0.65, width = 0.1),
    alpha = (low = -10.0, high = 22.0, width = 5.0),
    log_Re = (low = log(1e6), high = log(2e7), width = 0.5)
)

"""
    network_input(profile, alpha, Re)

Network input for one operating point: the shape parameters, `alpha` [deg] and `log(Re)`,
each scaled to about [-1, 1] over the trained range.
"""
function network_input(profile::LEIProfile, alpha, Re)
    return [
        (profile.t - 0.075) / 0.045,
        (profile.eta - 0.24) / 0.16,
        (profile.kappa - 0.1) / 0.06,
        (profile.delta + 4) / 4,
        (profile.lambda - 0.25) / 0.15,
        (alpha - 6) / 16,
        (log(Re) - log(5e6)) / 1.5
    ]
end

"""
    excess(value, low, high, width)

Squared distance of `value` outside `[low, high]`, in units of `width`; zero inside.
"""
function excess(value, low, high, width)
    distance = max(low - value, value - high, zero(value))
    return (distance / width)^2
end

excess(value, range::NamedTuple) = excess(value, range.low, range.high, range.width)

"""
    alpha_excess(alpha)

How far `alpha` [deg] lies outside the trained angles of attack, as in [`excess`](@ref).
"""
alpha_excess(alpha) = excess(alpha, TRAINED_RANGE.alpha)

"""
    shape_excess(profile, Re)

How far `profile` and `Re` lie outside the trained shapes and Reynolds numbers, as the
sum of [`excess`](@ref) over every bound.
"""
function shape_excess(profile::LEIProfile, Re)
    range = TRAINED_RANGE
    kappa_low = max(range.kappa.low, profile.t / 2)
    kappa_high = min(range.kappa.high, 2.5 * profile.t)
    return excess(profile.t, range.t) + excess(profile.eta, range.eta) +
           excess(profile.kappa, kappa_low, kappa_high, range.kappa.width) +
           excess(profile.delta, range.delta) + excess(profile.lambda, range.lambda) +
           excess(profile.phi, range.phi) + excess(log(Re), range.log_Re)
end
