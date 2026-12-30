"""
    LEIProfile(; t, eta, kappa, delta, lambda, phi=0.65)

Shape of a leading-edge-inflatable kite profile in the parameters of the profile
generator of Masure's MSc thesis (TU Delft, 2025), all relative to the chord except `delta`.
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

function LEIProfile(t::Real, eta::Real, kappa::Real, delta::Real, lambda::Real, phi::Real)
    LEIProfile(promote(t, eta, kappa, delta, lambda, phi)...)
end

"""
    read_ranges(file) -> NamedTuple

The `low` and `high` bound and the `width` of each quantity in the TOML `file`, by name.
"""
function read_ranges(file::AbstractString)
    return (; (Symbol(name) => (low = range["low"], high = range["high"],
                   width = range["width"]) for (name, range) in TOML.parsefile(file))...)
end

"""
    TRAINED_RANGE_FILE

The TOML file holding [`TRAINED_RANGE`](@ref).
"""
const TRAINED_RANGE_FILE = joinpath(pkgdir(LeadingFoil), "data", "trained_range.toml")

include_dependency(TRAINED_RANGE_FILE)

"""
    TRAINED_RANGE

Bounds of the CFD data the network was trained on, and the distance past each bound at
which the out-of-data penalty reaches one, for `Re` in `log(Re)`. `kappa` is also bounded
by `t/2` and `2.5t`.
"""
const TRAINED_RANGE = read_ranges(TRAINED_RANGE_FILE)

"""
    network_input(profile, alpha, Re)

Network input for one operating point: the shape parameters, `sind(alpha)`,
`cosd(alpha)`, `sind(2alpha)` and `log(Re)`, with `alpha` in degrees.
"""
function network_input(profile::LEIProfile, alpha, Re)
    return [profile.t, profile.eta, profile.kappa, profile.delta, profile.lambda,
        sind(alpha), cosd(alpha), sind(2alpha), log(Re)]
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

How far `alpha` [deg], less its full turns, lies outside the trained angles of attack, as
in [`excess`](@ref).
"""
alpha_excess(alpha) = excess(alpha - 360 * round(alpha / 360), TRAINED_RANGE.alpha)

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
           excess(profile.phi, range.phi) +
           excess(log(Re), log(range.Re.low), log(range.Re.high), range.Re.width)
end
