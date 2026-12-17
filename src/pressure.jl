"""
    TUBE_ANGLES

Angles around the tube [deg] at which [`pressure_distribution`](@ref) gives the pressure:
zero at the leading edge, positive over its top, and past -180 round its rear.
"""
const TUBE_ANGLES = collect(-250.0:10.0:110.0)

"""
    CANOPY_X

Chordwise positions [-] at which [`pressure_distribution`](@ref) gives the pressure on
each canopy face, closer together towards the tube and the trailing edge.
"""
const CANOPY_X = 0.02 .+ 0.98 .* (1 .- cospi.(range(0, 1, 24))) ./ 2

"""
    PRESSURE_OUTPUTS

Number of pressure coefficients the network gives after the coefficients and the
convergence logit: one per tube angle and two per canopy position.
"""
const PRESSURE_OUTPUTS = length(TUBE_ANGLES) + 2 * length(CANOPY_X)

"""
    split_stations(values) -> (; tube, upper, lower)

The `PRESSURE_OUTPUTS` values at the stations, parted into those at [`TUBE_ANGLES`](@ref)
and those at [`CANOPY_X`](@ref) on the upper and the lower canopy face.
"""
function split_stations(values::AbstractVector)
    n_tube, n_canopy = length(TUBE_ANGLES), length(CANOPY_X)
    return (tube = values[1:n_tube], upper = values[n_tube .+ (1:n_canopy)],
        lower = values[(n_tube + n_canopy) .+ (1:n_canopy)])
end

"""
    pressure_distribution(profile, alpha, Re; model_size=:large, network)
        -> (; tube, upper, lower, load, confidence)

Pressure coefficients of `profile` at angle of attack `alpha` [deg] and Reynolds number
`Re`: on the tube at [`TUBE_ANGLES`](@ref), on the upper and lower canopy faces at
[`CANOPY_X`](@ref), and the `load` across the canopy, lower minus upper face, positive
pushing it up. A station beyond where the surface ends for this shape holds the value at
that end. `confidence`, `model_size` and `network` are those of [`coefficients`](@ref);
past the CFD's angles of attack the pressure was not trained.
"""
function pressure_distribution(profile::LEIProfile, alpha, Re;
        model_size::Symbol = DEFAULT_MODEL_SIZE, network::Network = NETWORKS[model_size])
    output = network_output(network, network_input(profile, alpha, Re))
    (; tube, upper, lower) = split_stations(@view output[5:end])
    return (; tube, upper, lower, load = lower .- upper,
        confidence = trained_confidence(output[4], profile, alpha, Re))
end
