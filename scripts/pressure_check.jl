# Integrates the pressure distribution over the held-out shapes, on each case's CFD
# geometry, and compares its lift and moment with the network's and the CFD's:
#   julia --project=scripts -t auto scripts/pressure_check.jl [network file] [figure]
include("train.jl")

using LeadingFoil: read_network
using CairoMakie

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

profile_of(case::MasureCase) = LEIProfile(case.t, case.eta, case.kappa, case.delta,
    case.lambda, case.phi)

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
        net = coefficients(profile_of(case), case.alpha, case.Re; network)
        pressure = pressure_distribution(profile_of(case), case.alpha, case.Re; network)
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
    plot_distributions(file, network, cases)

The network's and the CFD's pressure on the tube and the canopy faces of `cases`.
"""
function plot_distributions(file, network, cases)
    figure = Figure(size = (1100, 330 * length(cases)))
    for (row, case) in enumerate(cases)
        net = pressure_distribution(profile_of(case), case.alpha, case.Re; network)
        points = surface_points(case)
        x, y, cp = eachcol(points)
        tube, upper, lower = surface_parts(points, case.t)
        Label(figure[row, 1:3, Top()], @sprintf(
            "held-out t=%g eta=%g kappa=%g delta=%g lambda=%g, alpha=%g, Re=%.0e",
            case.t, case.eta, case.kappa, case.delta, case.lambda, case.alpha, case.Re);
            font = :bold, padding = (0, 0, 8, 0))
        tube_axis = Axis(figure[row, 1]; xlabel = "tube angle [deg]", ylabel = "Cp",
            yreversed = true)
        lines!(tube_axis, TUBE_ANGLES, net.tube; color = :black, label = "LeadingFoil")
        scatter!(tube_axis, unwrapped_tube_angles(x[tube], y[tube], case.t), cp[tube];
            color = :black, marker = :circle, label = "CFD")
        canopy_axis = Axis(figure[row, 2]; xlabel = "x/c",
            ylabel = "Cp, upper face red, lower blue", yreversed = true)
        for (face, values, colour) in ((upper, net.upper, :red), (lower, net.lower, :blue))
            lines!(canopy_axis, CANOPY_X, values; color = colour)
            scatter!(canopy_axis, x[face], cp[face]; color = colour)
        end
        load_axis = Axis(figure[row, 3]; xlabel = "x/c", ylabel = "load, lower - upper")
        lines!(load_axis, CANOPY_X, net.load; color = :black)
        truth = as_pressure(pressure_targets(case))
        scatter!(load_axis, CANOPY_X, truth.lower .- truth.upper; color = :black)
    end
    Legend(figure[length(cases) + 1, :], contents(figure[1, 1])[1];
        orientation = :horizontal, framevisible = false)
    save(file, figure)
end

function check(network_file = LeadingFoil.WEIGHTS_FILE,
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
    picks = [first(filter(c -> c.Re == 5e6 && c.alpha == alpha && c.t == 0.1, test))
             for alpha in (6, 16)]
    plot_distributions(figure, network, picks)
end

if abspath(PROGRAM_FILE) == @__FILE__
    check(ARGS...)
end
