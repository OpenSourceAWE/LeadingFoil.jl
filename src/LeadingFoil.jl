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
    profile_coordinates, TUBE_ANGLES, CANOPY_X
export plot_profiles, plot_shape_parameters, plot_polars, plot_pressure

include("network.jl")
include("profile.jl")
include("shape.jl")
include("post_stall.jl")
include("coefficients.jl")
include("pressure.jl")
include("plotting.jl")

"""
    WEIGHTS_FILE

The TOML file holding the trained network.
"""
const WEIGHTS_FILE = joinpath(pkgdir(LeadingFoil), "data", "network.toml")

include_dependency(WEIGHTS_FILE)

"""
    NETWORK

The trained network [`coefficients`](@ref) uses unless given another.
"""
const NETWORK = read_network(WEIGHTS_FILE)

include("precompile.jl")

end
