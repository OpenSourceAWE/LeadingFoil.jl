# Compares a trained network with Masure's Extra-Trees on the held-out shapes:
#   julia --project=scripts scripts/compare.jl queries <run directory>
#   python scripts/extra_trees.py <run directory> <run directory>/query.csv
#   julia --project=scripts scripts/compare.jl report <run directory>
# Extra-Trees: Masure, K. R. G.: Regression Model of Leading Edge Inflatable Kite Profile
#   Aerodynamics. MSc thesis, TU Delft, 2025.
#   https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9
include("masure_data.jl")

using LeadingFoil
using LeadingFoil: read_network
using CairoMakie, Printf, Statistics

const PLOT_RE = 5e6

read_csv(file) = (lines = readlines(file); header = split(lines[1], ',');
    [Dict(zip(header, split(line, ','))) for line in lines[2:end]])

number(row, key) = parse(Float64, row[key])

profile_of(row) = LEIProfile(number(row, "t"), number(row, "eta"), number(row, "kappa"),
    number(row, "delta"), number(row, "lambda"), number(row, "phi"))

"""
    sweeps(run_dir) -> (polar, camber)

The held-out shape whose polar and camber sweep the figures show, and the query points of
both sweeps at `PLOT_RE`.
"""
function sweeps(run_dir)
    test = filter(row -> row["set"] == "test" && number(row, "Re") == PLOT_RE,
        read_csv(joinpath(run_dir, "cases.csv")))
    shape = profile_of(first(filter(row -> number(row, "kappa") == 0.1 &&
                                         number(row, "t") == 0.1, test)))
    polar = [(shape, alpha) for alpha in -20:0.25:40]
    camber = [(LEIProfile(shape.t, shape.eta, kappa, shape.delta, shape.lambda, shape.phi),
               6.0) for kappa in 0.05:0.001:0.16]
    return polar, camber
end

function queries(run_dir)
    open(joinpath(run_dir, "query.csv"), "w") do io
        println(io, "Re,t,eta,kappa,delta,lambda,phi,alpha")
        for (shape, alpha) in vcat(sweeps(run_dir)...)
            println(io, join((PLOT_RE, shape.t, shape.eta, shape.kappa, shape.delta,
                    shape.lambda, shape.phi, alpha), ','))
        end
    end
end

"""
    error_table(rows, network)

Mean absolute errors of the network and the trees on the held-out converged cases, by
Reynolds number and angle-of-attack band.
"""
function error_table(rows, network)
    println("| Re | alpha [deg] | n | cl net / trees | cd net / trees | cm net / trees |")
    println("|---|---|---|---|---|---|")
    bands = (("-10 to 16", a -> a <= 16), ("18 to 22", a -> a >= 18), ("all", a -> true))
    for Re in (1e6, 5e6, 2e7, nothing), (band, in_band) in bands
        selected = filter(row -> (Re === nothing || number(row, "Re") == Re) &&
                                 in_band(number(row, "alpha")), rows)
        isempty(selected) && continue
        net = [coefficients(profile_of(r), number(r, "alpha"), number(r, "Re"); network)
               for r in selected]
        mae(key, value) = mean(abs.(value .- number.(selected, key)))
        @printf("| %s | %s | %d | %.4f / %.4f | %.5f / %.5f | %.4f / %.4f |\n",
            Re === nothing ? "all" : @sprintf("%.0e", Re), band, length(selected),
            mae("cl", getfield.(net, :cl)), mae("cl", number.(selected, "cl_trees")),
            mae("cd", getfield.(net, :cd)), mae("cd", number.(selected, "cd_trees")),
            mae("cm", getfield.(net, :cm)), mae("cm", number.(selected, "cm_trees")))
    end
end

function report(run_dir)
    network = read_network(joinpath(run_dir, "network.toml"))
    error_table(read_csv(joinpath(run_dir, "extra_trees_test.csv")), network)
    trees = read_csv(joinpath(run_dir, "extra_trees_query.csv"))
    cases = read_csv(joinpath(run_dir, "cases.csv"))
    polar, camber = sweeps(run_dir)
    plot_polar(joinpath(run_dir, "polar.png"), polar, trees[1:length(polar)], cases,
        network)
    plot_camber(joinpath(run_dir, "camber.png"), camber, trees[(length(polar) + 1):end],
        cases, network)
end

same_shape(row, shape) = all(number(row, String(f)) == getfield(shape, f)
                             for f in (:t, :eta, :kappa, :delta, :lambda))

"""
    legend_below!(figure)

One horizontal legend under the panels of `figure`, for the series of its first panel.
"""
legend_below!(figure) = Legend(figure[2, :], contents(figure[1, 1])[1];
    orientation = :horizontal, framevisible = false)

function plot_polar(file, polar, trees, cases, network)
    shape = first(polar)[1]
    alpha = last.(polar)
    net = [coefficients(shape, a, PLOT_RE; network) for a in alpha]
    cfd = filter(row -> number(row, "Re") == PLOT_RE && same_shape(row, shape), cases)
    figure = Figure(size = (1100, 370))
    for (i, key) in enumerate(("cl", "cd", "cm"))
        axis = Axis(figure[1, i]; xlabel = "alpha [deg]", ylabel = key)
        lines!(axis, alpha, number.(trees, key * "_trees"); label = "Extra-Trees")
        lines!(axis, alpha, getfield.(net, Symbol(key)); label = "LeadingFoil")
        for (ok, marker) in (("1", :circle), ("0", :xcross))
            points = filter(row -> row["converged"] == ok, cfd)
            scatter!(axis, number.(points, "alpha"), number.(points, key);
                color = :black, marker, label = ok == "1" ? "CFD" : "CFD, not converged")
        end
    end
    axis = Axis(figure[1, 4]; xlabel = "alpha [deg]", ylabel = "confidence")
    lines!(axis, alpha, getfield.(net, :confidence); color = Makie.wong_colors()[2])
    ylims!(axis, 0, 1.05)
    legend_below!(figure)
    Label(figure[0, :],
        @sprintf("held-out shape t=%g eta=%g kappa=%g delta=%g lambda=%g, Re=%.0e", shape.t,
            shape.eta, shape.kappa, shape.delta, shape.lambda, PLOT_RE))
    save(file, figure)
end

function plot_camber(file, camber, trees, cases, network)
    kappa = [shape.kappa for (shape, _) in camber]
    shape, alpha = first(camber)
    net = [coefficients(s, a, PLOT_RE; network) for (s, a) in camber]
    cfd = filter(row -> number(row, "Re") == PLOT_RE && number(row, "alpha") == alpha &&
                        row["converged"] == "1" &&
                        all(number(row, String(f)) == getfield(shape, f)
                            for f in (:t, :eta, :delta, :lambda)), cases)
    figure = Figure(size = (1100, 370))
    for (i, key) in enumerate(("cl", "cd", "cm"))
        axis = Axis(figure[1, i]; xlabel = "kappa [-]", ylabel = key)
        lines!(axis, kappa, number.(trees, key * "_trees"); label = "Extra-Trees")
        lines!(axis, kappa, getfield.(net, Symbol(key)); label = "LeadingFoil")
        scatter!(axis, number.(cfd, "kappa"), number.(cfd, key); color = :black,
            label = "CFD")
    end
    axis = Axis(figure[1, 4]; xlabel = "kappa [-]", ylabel = "confidence")
    lines!(axis, kappa, getfield.(net, :confidence); color = Makie.wong_colors()[2])
    ylims!(axis, 0, 1.05)
    legend_below!(figure)
    Label(figure[0, :],
        @sprintf("camber sweep t=%g eta=%g delta=%g lambda=%g, alpha=%g deg, Re=%.0e",
            shape.t, shape.eta, shape.delta, shape.lambda, alpha, PLOT_RE))
    save(file, figure)
end

if abspath(PROGRAM_FILE) == @__FILE__
    ARGS[1] == "queries" ? queries(ARGS[2]) : report(ARGS[2])
end
