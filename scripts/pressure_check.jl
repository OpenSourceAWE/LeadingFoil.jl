# Integrates the pressure distribution over the held-out shapes, on each case's CFD
# geometry, and compares its lift and moment with the network's and the CFD's:
#   julia --project=scripts -t auto scripts/pressure_check.jl [network file] [figure]
include("train.jl")

using LeadingFoil: read_network
using CairoMakie
import MakieControlPlots

"""
    contour_loads(contour) -> (fx, fy, moment)

Pressure force along and normal to the chord, and its nose-up moment about the quarter
chord, of the closed polygon whose rows are `x`, `y` and `Cp`.
"""
function contour_loads(contour::AbstractMatrix)
    x, y, cp = eachcol(contour)
    next = [2:length(x); 1]
    orientation = sign(sum(x .* y[next] .- x[next] .* y))
    pressure = (cp .+ cp[next]) ./ 2
    fx = -orientation .* pressure .* (y[next] .- y)
    fy = orientation .* pressure .* (x[next] .- x)
    moment = (y .+ y[next]) ./ 2 .* fx .- ((x .+ x[next]) ./ 2 .- 0.25) .* fy
    return sum(fx), sum(fy), sum(moment)
end

"""
    station_contour(points, t, pressure) -> Matrix

The stations of one case's surface, from the lower face's trailing edge round the tube to
the upper face's, as rows of `x`, `y` and the pressure at them; the shape is the CFD's
`points`, and stations beyond its surface are left out.
"""
function station_contour(points::AbstractMatrix, t, pressure)
    x, y = points[:, 1], points[:, 2]
    tube, upper, lower = surface_parts(points, t)
    angles = unwrapped_tube_angles(x[tube], y[tube], t)
    on_surface = minimum(angles) .<= TUBE_ANGLES .<= maximum(angles)
    radius = t / 2
    tube_rows = [
        radius .* (1 .- cosd.(TUBE_ANGLES)) radius .* sind.(TUBE_ANGLES) pressure.tube]
    function face_rows(face, cp)
        inside = minimum(x[face]) .<= CANOPY_X .<= maximum(x[face])
        return [CANOPY_X interpolate_stations(x[face], y[face], CANOPY_X) cp][inside, :]
    end
    return [reverse(face_rows(lower, pressure.lower); dims = 1); tube_rows[on_surface, :];
            face_rows(upper, pressure.upper)]
end

"""
    integrated(contour, alpha) -> (; cl, cm)

Lift and quarter-chord moment coefficients of the pressure on `contour` at `alpha` [deg].
"""
function integrated(contour, alpha)
    fx, fy, moment = contour_loads(contour)
    return (cl = fy * cosd(alpha) - fx * sind(alpha), cm = moment)
end

"""
    as_pressure(values) -> NamedTuple

Pressure at the stations in the layout `pressure_distribution` returns.
"""
function as_pressure(values::AbstractVector)
    n_tube, n_canopy = length(TUBE_ANGLES), length(CANOPY_X)
    return (tube = values[1:n_tube], upper = values[n_tube .+ (1:n_canopy)],
        lower = values[(n_tube + n_canopy) .+ (1:n_canopy)])
end

surface_points(case) = read_surface(joinpath(case.folder, "OF_Cp", "cp_$(case.name).dat"))

"""
    integration_gaps(network, cases) -> Vector{NamedTuple}

For each case: the network's coefficients, the lift and moment of its pressure and of the
CFD pressure at the same stations, both integrated on the CFD shape, and the CFD's own.
"""
function integration_gaps(network, cases)
    rows = Vector{Any}(undef, length(cases))
    Threads.@threads for i in eachindex(cases)
        case = cases[i]
        points = surface_points(case)
        net = coefficients(profile(case), case.alpha, case.Re; network)
        pressure = pressure_distribution(profile(case), case.alpha, case.Re; network)
        truth = as_pressure(pressure_targets(case))
        rows[i] = (net, cfd = (cl = case.cl, cm = case.cm),
            net_pressure = integrated(station_contour(points, case.t, pressure),
                case.alpha),
            cfd_pressure = integrated(station_contour(points, case.t, truth), case.alpha))
    end
    return rows
end

function print_gap(label, a, b)
    gap(key) = abs.(getfield.(a, key) .- getfield.(b, key))
    @printf("| %s | %.4f / %.4f / %.4f | %.4f / %.4f / %.4f |\n", label,
        quantile(gap(:cl), [0.5, 0.9, 0.99])..., quantile(gap(:cm), [0.5, 0.9, 0.99])...)
end

"""
    pressure_reference(case, color)

The CFD pressure of `case` on its tube and canopy faces, as a reference of
`plot_pressure` drawn in `color`.
"""
function pressure_reference(case::MasureCase, color)
    points = surface_points(case)
    x, y, cp = eachcol(points)
    tube, upper, lower = surface_parts(points, case.t)
    return (label = @sprintf("CFD, α=%g°", case.alpha), color,
        tube_angle = unwrapped_tube_angles(x[tube], y[tube], case.t), tube = cp[tube],
        upper_x = x[upper], upper = cp[upper], lower_x = x[lower], lower = cp[lower])
end

"""
    plot_distributions(file, network, cases)

The network's and the CFD's pressure of `cases`, one shape at one Reynolds number.
"""
function plot_distributions(file, network, cases)
    case = first(cases)
    figure = plot_pressure(profile(case), [c.alpha for c in cases], case.Re; network,
        references = pressure_reference.(cases, Makie.wong_colors()[eachindex(cases)]),
        title = "held-out shape")
    save(file, figure; px_per_unit = 1.5)
end

function check(network_file = LeadingFoil.weights_file(LeadingFoil.DEFAULT_MODEL_SIZE),
        figure = joinpath(@__DIR__, "..", "output", "pressure.png"))
    network = read_network(network_file)
    cases = training_cases()
    split = split_shapes(cases)
    test = filter(c -> split[shape_key(c)] == :test && converged(c) &&
                           isfile(joinpath(c.folder, "OF_Cp", "cp_$(c.name).dat")), cases)
    rows = integration_gaps(network, test)
    println("held-out converged cases with pressure: $(length(rows))")
    println("| integrated pressure against | cl 50% / 90% / 99% | cm 50% / 90% / 99% |")
    println("|---|---|---|")
    print_gap("network's own coefficients", getfield.(rows, :net_pressure),
        getfield.(rows, :net))
    print_gap("CFD coefficients", getfield.(rows, :net_pressure), getfield.(rows, :cfd))
    print_gap("CFD pressure at the stations against CFD coefficients",
        getfield.(rows, :cfd_pressure), getfield.(rows, :cfd))
    print_gap("network coefficients against CFD", getfield.(rows, :net),
        getfield.(rows, :cfd))
    shape = shape_key(first(filter(c -> c.Re == 5e6 && c.alpha == 16 && c.t == 0.1, test)))
    picks = [only(filter(c -> c.Re == 5e6 && c.alpha == alpha && shape_key(c) == shape,
                      test)) for alpha in (6, 16)]
    plot_distributions(figure, network, picks)
end

if abspath(PROGRAM_FILE) == @__FILE__
    check(ARGS...)
end
