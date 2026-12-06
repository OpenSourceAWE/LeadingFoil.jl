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
middle and the high end of the trained range of that parameter, the others held.
"""
function plot_shape_parameters end

"""
    plot_polars(profiles, Re; alpha=-180:0.5:180, labels, references=(),
        network=NETWORK, title="", quantities=(:cl, :cd, :cm, :confidence),
        shapes=false, size) -> Figure

`quantities` of [`coefficients`](@ref) against `alpha` [deg], one panel each and one curve
per profile and Reynolds number: `profiles` and `Re` are each one value or a vector, paired
as in broadcasting. Where `alpha` leaves the trained angles of attack, -10° to 22°, they
are shaded. `shapes` draws the profiles in a column of their own at the left. Each of
`references`, a `NamedTuple` with `label`, `alpha`, `cl`, `cd`, `cm` and optionally `color`
and `marker`, is drawn as markers; entries sharing a label share one legend entry. `size`
is the figure's size in pixels.
"""
function plot_polars end

"""
    plot_pressure(profile, alpha, Re; labels, references=(), network=NETWORK,
        title="") -> Figure

[`pressure_distribution`](@ref) of `profile` at each angle of attack in `alpha` [deg]: the
pressure coefficient round the tube against [`TUBE_ANGLES`](@ref), on both canopy faces
against [`CANOPY_X`](@ref), and the load across the canopy, beside the profile's shape.
Each of `references`, a `NamedTuple` with `label`, `tube_angle`, `tube`, `upper_x`,
`upper`, `lower_x`, `lower` and optionally `color`, is drawn as markers.
"""
function plot_pressure end
