# The methods are in the LeadingFoilMakieExt extension, loaded with MakieControlPlots.

"""
    plot_profiles(profiles; labels, title="") -> Figure

The shape of each of `profiles`, an [`LEIProfile`](@ref) or a vector of them, over the
chord, from [`profile_coordinates`](@ref). `labels` name them in the legend.
"""
function plot_profiles end

"""
    plot_shape_parameters(profile=LEIProfile(t=0.08, eta=0.2, kappa=0.1, delta=-2,
        lambda=0.2); title="") -> Figure

One panel per shape parameter of `profile`, each drawing its shape at the low end, the
middle and the high end of the trained range of that parameter, the others held; `phi`,
trained at 0.65 alone, is drawn at 0.5, 0.65 and 0.8.
"""
function plot_shape_parameters end

"""
    plot_pressure(profile, alpha, Re; labels, references=(), model_size=:large, network,
        title="") -> Figure

[`pressure_distribution`](@ref) of `profile` at each angle of attack in `alpha` [deg]: the
pressure coefficient round the tube against [`TUBE_ANGLES`](@ref), on both canopy faces
against [`CANOPY_X`](@ref), and the load across the canopy, beside the profile's shape.
Each of `references`, a `NamedTuple` with `label`, `tube_angle`, `tube`, `upper_x`,
`upper`, `lower_x`, `lower` and optionally `color`, is drawn as markers. `model_size` and
`network` are those of [`coefficients`](@ref). The Reynolds number follows `title`.
"""
function plot_pressure end
