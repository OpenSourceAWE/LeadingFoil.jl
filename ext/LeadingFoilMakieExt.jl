module LeadingFoilMakieExt

using MakieControlPlots.Makie, LeadingFoil
import MakieControlPlots
using LeadingFoil: DEFAULT_MODEL_SIZE, NETWORKS, TRAINED_RANGE, Network

"fill colour of the trained angles of attack"
const TRAINED_COLOUR = (:grey, 0.2)
"markers of the reference datasets, in turn"
const REFERENCE_MARKERS = (:circle, :xcross, :rect, :utriangle, :diamond)
"Greek symbol and unit of each shape parameter"
const PARAMETER_LABELS = (t = "t [-]", eta = "η [-]", kappa = "κ [-]", delta = "δ [°]",
    lambda = "λ [-]", phi = "φ [-]")
"profile the shape-parameter panels vary"
const BASE_PROFILE = LEIProfile(t = 0.08, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)

"""
    series_colour(i)

Colour of the `i`-th series of a plot, the palette starting over once it runs out.
"""
series_colour(i) = Makie.wong_colors()[mod1(i, length(Makie.wong_colors()))]

"""
    parameter_text(profile, names=fieldnames(LEIProfile))

The shape parameters `names` of `profile` as one short line of text.
"""
parameter_text(profile::LEIProfile, names = fieldnames(LEIProfile)) = join(
    ("$(split(PARAMETER_LABELS[name])[1])=$(round(getfield(profile, name); sigdigits = 3))"
     for name in names), " ")

reynolds_text(Re) = "Re=" * replace(string(round(Re; sigdigits = 3)), r"\.0e" => "e")

"""
    default_labels(profiles, Re)

A label per pair of profile and Reynolds number naming what differs between the pairs.
"""
function default_labels(profiles, Re)
    names = [name for name in fieldnames(LEIProfile)
             if !allequal(getfield.(profiles, name))]
    return map(profiles, Re) do profile, reynolds
        isempty(names) && return reynolds_text(reynolds)
        text = parameter_text(profile, names)
        allequal(Re) ? text : "$text $(reynolds_text(reynolds))"
    end
end

"""
    legend_below!(figure, axis, row)

One horizontal legend of the series of `axis` across `figure` at `row`.
"""
legend_below!(figure, axis, row) = Legend(figure[row, :], axis; orientation = :horizontal,
    tellwidth = false, tellheight = true, framevisible = false, merge = true)

title_row!(figure, title) = isempty(title) ||
    Label(figure[0, :], title; fontsize = 1.25 * Makie.theme(:fontsize)[], font = :bold)

"""
    profile_lines!(axis, profile; drop=0, label=nothing, kwargs...)

The tube and canopy of `profile` drawn into `axis` in one colour, `drop` [-] lower.
"""
function profile_lines!(axis, profile::LEIProfile; drop = 0, label = nothing, kwargs...)
    (; tube, canopy) = profile_coordinates(profile)
    lines!(axis, tube[:, 1], tube[:, 2] .- drop; kwargs...)
    lines!(axis, canopy[:, 1], canopy[:, 2] .- drop; label, kwargs...)
end

"""
    profile_axis(position, profiles; width, headroom=0.02, kwargs...)

An axis at `position` framing the shapes of `profiles` at equal scale in x and y, `width`
pixels wide, with `headroom` [-] free above them.
"""
function profile_axis(position, profiles; width, headroom = 0.02, kwargs...)
    coordinates = profile_coordinates.(profiles)
    low = minimum(minimum(shape.tube[:, 2]) for shape in coordinates) - 0.02
    high = maximum(maximum(shape.canopy[:, 2]) for shape in coordinates) + headroom
    return Axis(position; xlabel = "x/c [-]", ylabel = "y/c [-]",
        limits = (-0.03, 1.03, low, high), width, height = width * (high - low) / 1.06,
        kwargs...)
end

function LeadingFoil.plot_profiles(profiles; labels = nothing, title = "")
    profiles = profiles isa LEIProfile ? [profiles] : collect(profiles)
    labels = something(labels, parameter_text.(profiles))
    figure = Figure()
    axis = profile_axis(figure[1, 1], profiles; width = 800)
    for (i, profile) in enumerate(profiles)
        profile_lines!(axis, profile; color = series_colour(i), label = labels[i])
    end
    Legend(figure[2, 1], axis; tellwidth = false, tellheight = true, framevisible = false)
    title_row!(figure, title)
    resize_to_layout!(figure)
    return figure
end

"""
    parameter_sweep(profile, name)

Three copies of `profile` with the parameter `name` at the low end, the middle and the high
end of its trained range, or round 0.65 for `phi`, which was trained at that value alone.
"""
function parameter_sweep(profile::LEIProfile, name::Symbol)
    range = TRAINED_RANGE[name]
    values = name == :phi ? (0.5, 0.65, 0.8) :
             (range.low, (range.low + range.high) / 2, range.high)
    return [LEIProfile(; (field => getfield(profile, field)
                          for field in fieldnames(LEIProfile))..., name => value)
            for value in values]
end

function LeadingFoil.plot_shape_parameters(profile = BASE_PROFILE; title = "")
    figure = Figure()
    names = fieldnames(LEIProfile)
    sweeps = [parameter_sweep(profile, name) for name in names]
    for (i, (name, sweep)) in enumerate(zip(names, sweeps))
        axis = profile_axis(figure[fldmod1(i, 3)...], reduce(vcat, sweeps); width = 360,
            headroom = 0.07, title = PARAMETER_LABELS[name])
        for (changed, colour) in zip(sweep, Makie.wong_colors())
            profile_lines!(axis, changed; color = colour,
                label = string(round(getfield(changed, name); sigdigits = 3)))
        end
        axislegend(axis; position = :rt, orientation = :horizontal, framevisible = false,
            labelsize = 12, patchsize = (14, 5), padding = (0, 4, 0, 2))
    end
    title_row!(figure, title)
    resize_to_layout!(figure)
    return figure
end

"""
    reference_colour(reference, i)

The `color` a reference dataset names, else the `i`-th colour of the palette.
"""
reference_colour(reference, i) = get(reference, :color, series_colour(i))

"""
    reference_marker(reference, i)

The `marker` a reference dataset names, else the `i`-th of `REFERENCE_MARKERS`.
"""
reference_marker(reference, i) =
    get(reference, :marker, REFERENCE_MARKERS[mod1(i, length(REFERENCE_MARKERS))])

"""
    shade_trained_alpha!(axis)

The trained angles of attack of `axis` shaded behind its curves.
"""
shade_trained_alpha!(axis) = vspan!(axis, TRAINED_RANGE.alpha.low, TRAINED_RANGE.alpha.high;
    color = TRAINED_COLOUR, label = "trained α")

"Whether every angle of attack in `alpha` [deg] lies in the trained range."
all_trained(alpha) =
    TRAINED_RANGE.alpha.low <= minimum(alpha) && maximum(alpha) <= TRAINED_RANGE.alpha.high

"Ticks every 45° where `alpha` spans half the circle or more, else Makie's own."
angle_ticks(alpha) = maximum(alpha) - minimum(alpha) >= 180 ? (-180:45:180) :
                     Makie.automatic

"axis label of each quantity `plot_polars` draws"
const QUANTITY_LABELS = (cl = "CL [-]", cd = "CD [-]", cm = "CM [-]",
    confidence = "confidence [-]")

"""
    stacked_shapes!(axis, profiles)

The shapes of `profiles` in `axis`, one under the other in the palette's colours.
"""
function stacked_shapes!(axis, profiles)
    spacing = 1.5 * maximum(profile.t for profile in profiles) + 0.1
    for (i, profile) in enumerate(profiles)
        profile_lines!(axis, profile; drop = (i - 1) * spacing, color = series_colour(i))
    end
    hidedecorations!(axis)
    hidespines!(axis)
end

"""
    plot_polars(profiles, Re; alpha=-180:0.5:180, labels, references=(), model_size=:large,
        network, title="", quantities=(:cl, :cd, :cm, :confidence), shapes=false, size)
        -> Figure

`quantities` of [`coefficients`](@ref) against `alpha` [deg], one panel each and one curve
per profile and Reynolds number: `profiles`, an [`LEIProfile`](@ref) or a vector of them,
and `Re` are each one value or a vector, paired as in broadcasting. Where `alpha` leaves
the trained angles of attack, -10° to 22°, they are shaded. `shapes` draws the profiles in
a column of their own at the left. Each of `references`, a `NamedTuple` with `label`,
`alpha`, `cl`, `cd`, `cm` and optionally `color` and `marker`, is drawn as markers; entries
sharing a label share one legend entry, a black marker where they name their own `color`.
`model_size` and `network` are those of [`coefficients`](@ref). `size` is the figure's
size in pixels.
"""
function MakieControlPlots.plot_polars(
        profiles::Union{LEIProfile, AbstractVector{<:LEIProfile}}, Re;
        alpha = -180:0.5:180, labels = nothing, references = (),
        model_size::Symbol = DEFAULT_MODEL_SIZE, network::Network = NETWORKS[model_size],
        title = "", quantities = (:cl, :cd, :cm, :confidence), shapes = false,
        size = nothing)
    pairs = tuple.(profiles isa LEIProfile ? [profiles] : profiles, Re)
    profiles, Re = first.(pairs), last.(pairs)
    labels = something(labels, default_labels(profiles, Re))
    columns = length(quantities) <= 3 ? length(quantities) : 2
    rows = cld(length(quantities), columns)
    figure = Figure(; size = something(size, (550 * (columns + shapes), 330 * rows + 100)))
    if shapes
        stacked_shapes!(Axis(figure[1:rows, 1]; aspect = DataAspect()), profiles)
        colsize!(figure.layout, 1, Auto(0.7))
    end
    positions = [figure[row, column + shapes]
                 for (row, column) in fldmod1.(eachindex(quantities), columns)]
    axes = [Axis(position; xlabel = "α [°]", ylabel = QUANTITY_LABELS[key],
                xticks = angle_ticks(alpha))
            for (position, key) in zip(positions, quantities)]
    linkxaxes!(axes...)
    all_trained(alpha) || shade_trained_alpha!.(axes)
    for (i, (profile, reynolds)) in enumerate(zip(profiles, Re))
        polar = [coefficients(profile, angle, reynolds; network) for angle in alpha]
        for (axis, key) in zip(axes, quantities)
            lines!(axis, alpha, getfield.(polar, key); color = series_colour(i),
                label = labels[i])
        end
    end
    for (k, reference) in enumerate(references)
        colour = reference_colour(reference, length(profiles) + k)
        label = haskey(reference, :color) ? reference.label => (; color = :black) :
            reference.label
        for (axis, key) in zip(axes, quantities)
            # a panel the reference has no data for draws NaN, so its legend still names it
            values = get(reference, key, fill(NaN, length(reference.alpha)))
            scatter!(axis, reference.alpha, values; color = colour,
                marker = reference_marker(reference, k),
                strokecolor = :white, strokewidth = 1, label)
        end
    end
    :confidence in quantities &&
        ylims!(axes[findfirst(==(:confidence), quantities)], 0, 1.05)
    legend_below!(figure, axes[1], rows + 1)
    title_row!(figure, title)
    return figure
end

function LeadingFoil.plot_pressure(profile::LEIProfile, alpha, Re; labels = nothing,
        references = (), model_size::Symbol = DEFAULT_MODEL_SIZE,
        network::Network = NETWORKS[model_size], title = "")
    alpha = collect(alpha)
    labels = something(labels, ["α=$(round(angle; sigdigits = 3))°" for angle in alpha])
    figure = Figure(size = (1300, 800))
    tube_axis = Axis(figure[1, 1]; xlabel = "tube angle [°]", ylabel = "Cp [-]",
        yreversed = true, xticks = -240:60:120, title = "tube")
    canopy_axis = Axis(figure[1, 2]; xlabel = "x/c [-]", ylabel = "Cp [-]",
        yreversed = true, title = "canopy: upper face solid, lower dashed")
    load_axis = Axis(figure[1, 3]; xlabel = "x/c [-]", ylabel = "ΔCp [-]",
        title = "load across the canopy, lower minus upper")
    shape_axis = profile_axis(figure[2, 1:3], [profile]; width = 1150,
        title = parameter_text(profile))
    profile_lines!(shape_axis, profile; color = :black)
    for (i, angle) in enumerate(alpha)
        pressure = pressure_distribution(profile, angle, Re; network)
        colour = series_colour(i)
        lines!(tube_axis, TUBE_ANGLES, pressure.tube; color = colour, label = labels[i])
        lines!(canopy_axis, CANOPY_X, pressure.upper; color = colour)
        lines!(canopy_axis, CANOPY_X, pressure.lower; color = colour, linestyle = :dash)
        lines!(load_axis, CANOPY_X, pressure.load; color = colour)
    end
    for (k, reference) in enumerate(references)
        colour = reference_colour(reference, length(alpha) + k)
        marker = reference_marker(reference, k)
        scatter!(tube_axis, reference.tube_angle, reference.tube; color = colour, marker,
            markersize = 7, label = reference.label)
        for (x, cp) in ((reference.upper_x, reference.upper),
            (reference.lower_x, reference.lower))
            scatter!(canopy_axis, x, cp; color = colour, marker, markersize = 7)
        end
    end
    hlines!(load_axis, 0; color = :grey, linewidth = 1)
    legend_below!(figure, tube_axis, 3)
    title_row!(figure, isempty(title) ? reynolds_text(Re) : "$title, $(reynolds_text(Re))")
    resize_to_layout!(figure)
    return figure
end

end
