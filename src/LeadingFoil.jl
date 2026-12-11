"""
    LeadingFoil

Smooth, differentiable aerodynamic coefficients and surface pressure of
leading-edge-inflatable kite profiles from a small neural network trained on the CFD
data of

- Masure, K. R. G.: Regression Model of Leading Edge Inflatable Kite Profile
  Aerodynamics. MSc thesis, TU Delft, 2025.
  <https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9>
- Poland, J. A. W., Masure, K. R. G., Cayon, O., Schmehl, R.: Computational
  aerodynamics for soft-wing kite design. Wind Energy Science 11(11), 4147-4178, 2026.
  <https://doi.org/10.5194/wes-11-4147-2026>
- Masure, K. R. G.: RANS CFD dataset of leading-edge-inflatable kite profiles. Zenodo.
  <https://doi.org/10.5281/zenodo.16925833>
"""
module LeadingFoil

using PrecompileTools, TOML

export LEIProfile, coefficients, post_stall_coefficients, pressure_distribution,
    profile_coordinates, TUBE_ANGLES, CANOPY_X, MODEL_SIZES
export plot_profiles, plot_shape_parameters, plot_pressure

include("network.jl")
include("profile.jl")
include("shape.jl")
include("post_stall.jl")
include("coefficients.jl")
include("pressure.jl")
include("plotting.jl")

"""
    MODEL_SIZES

Sizes of the trained networks, from the fastest to the most accurate, as the
`model_size` of [`coefficients`](@ref) and [`pressure_distribution`](@ref).
"""
const MODEL_SIZES = (:small, :medium, :large)

"""
    DEFAULT_MODEL_SIZE

The size of the network [`coefficients`](@ref) uses unless given another.
"""
const DEFAULT_MODEL_SIZE = :large

"""
    weights_file(model_size)

The TOML file holding the trained network of `model_size`.
"""
weights_file(model_size) = joinpath(pkgdir(LeadingFoil), "data", "network_$model_size.toml")

foreach(include_dependency ∘ weights_file, MODEL_SIZES)

"""
    NETWORKS

The trained networks by size.
"""
const NETWORKS = NamedTuple{MODEL_SIZES}(read_network.(weights_file.(MODEL_SIZES)))

include("precompile.jl")

end
