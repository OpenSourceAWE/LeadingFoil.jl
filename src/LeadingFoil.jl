"""
    LeadingFoil

Smooth, differentiable aerodynamic coefficients of leading-edge-inflatable kite profiles
from a small neural network trained on Masure's CFD data.
"""
module LeadingFoil

using TOML

export LEIProfile, coefficients, post_stall_coefficients

include("network.jl")
include("profile.jl")
include("post_stall.jl")
include("coefficients.jl")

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

end
