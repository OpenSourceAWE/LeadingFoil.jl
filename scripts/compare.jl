# Compares a trained network with Masure's Extra-Trees on the held-out shapes:
#   julia --project=scripts scripts/compare.jl queries <run directory>
#   python scripts/extra_trees.py <run directory> <run directory>/query.csv
#   julia --project=scripts scripts/compare.jl report <run directory>
include("masure_data.jl")

using LeadingFoil
using LeadingFoil: read_network
using CairoMakie, Printf, Statistics
using MakieControlPlots: plot_polars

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
    polar = [(shape, alpha) for alpha in -20:1.0:40]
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
    held_out_errors(rows, network) -> Vector{NamedTuple}

Mean absolute errors of the network and the trees on the held-out converged cases `rows`,
by Reynolds number and angle-of-attack band; `Re` is `nothing` for all of them.
"""
function held_out_errors(rows, network)
    bands = (("-10 to 16", a -> a <= 16), ("18 to 22", a -> a >= 18), ("all", a -> true))
    errors = NamedTuple[]
    for Re in (1e6, 5e6, 2e7, nothing), (band, in_band) in bands
        selected = filter(row -> (Re === nothing || number(row, "Re") == Re) &&
                                 in_band(number(row, "alpha")), rows)
        isempty(selected) && continue
        net = [coefficients(profile_of(r), number(r, "alpha"), number(r, "Re"); network)
               for r in selected]
        mae(key, value) = mean(abs.(value .- number.(selected, key)))
        push!(errors, (; Re, band, n = length(selected),
            net = (cl = mae("cl", getfield.(net, :cl)), cd = mae("cd", getfield.(net, :cd)),
                cm = mae("cm", getfield.(net, :cm))),
            trees = (cl = mae("cl", number.(selected, "cl_trees")),
                cd = mae("cd", number.(selected, "cd_trees")),
                cm = mae("cm", number.(selected, "cm_trees")))))
    end
    return errors
end

function print_error_table(errors)
    println("| Re | alpha [deg] | n | cl net / trees | cd net / trees | cm net / trees |")
    println("|---|---|---|---|---|---|")
    for e in errors
        @printf("| %s | %s | %d | %.4f / %.4f | %.5f / %.5f | %.4f / %.4f |\n",
            e.Re === nothing ? "all" : @sprintf("%.0e", e.Re), e.band, e.n, e.net.cl,
            e.trees.cl, e.net.cd, e.trees.cd, e.net.cm, e.trees.cm)
    end
end

reynolds_text(Re) = replace(@sprintf("%.0e", Re), "e+0" => "e")

"""
    plot_accuracy(file, errors)

Bars of the held-out mean absolute errors of the network and the trees, per coefficient,
angle-of-attack band and Reynolds number.
"""
function plot_accuracy(file, errors)
    figure = Figure(size = (1100, 560))
    colours = Makie.wong_colors()[1:2]
    for (row, band) in enumerate(("-10 to 16", "18 to 22"))
        selected = filter(e -> e.Re !== nothing && e.band == band, errors)
        ticks = (eachindex(selected), reynolds_text.(getfield.(selected, :Re)))
        for (column, key) in enumerate((:cl, :cd, :cm))
            axis = Axis(figure[row, column]; xticks = ticks, xlabel = "Re [-]",
                ylabel = "error of $(uppercase(String(key))) [-]",
                title = "α from $(band)°")
            values = [[getfield(e.net, key) for e in selected];
                      [getfield(e.trees, key) for e in selected]]
            groups = [eachindex(selected); eachindex(selected)]
            side = repeat(1:2; inner = length(selected))
            barplot!(axis, groups, values; dodge = side, color = colours[side])
            ylims!(axis, 0, nothing)
        end
    end
    Legend(figure[3, :], [PolyElement(color = colour) for colour in colours],
        ["LeadingFoil", "Extra-Trees"]; orientation = :horizontal, framevisible = false)
    Label(figure[0, :], "mean absolute error on the held-out CFD shapes"; font = :bold,
        fontsize = 18)
    save(file, figure; px_per_unit = 1.5)
end

function report(run_dir)
    network = read_network(joinpath(run_dir, "network.toml"))
    errors = held_out_errors(read_csv(joinpath(run_dir, "extra_trees_test.csv")), network)
    print_error_table(errors)
    plot_accuracy(joinpath(run_dir, "accuracy.png"), errors)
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

"""
    reference(label, rows; suffix="")

The rows of a polar as a reference of `plot_polars`, their coefficients in the columns
`cl`, `cd` and `cm` followed by `suffix`.
"""
reference(label, rows; suffix = "") = (; label, alpha = number.(rows, "alpha"),
    cl = number.(rows, "cl" * suffix), cd = number.(rows, "cd" * suffix),
    cm = number.(rows, "cm" * suffix))

function plot_polar(file, polar, trees, cases, network)
    shape = first(polar)[1]
    cfd = filter(row -> number(row, "Re") == PLOT_RE && same_shape(row, shape), cases)
    references = [reference("CFD", filter(row -> row["converged"] == "1", cfd)),
        reference("CFD, not converged", filter(row -> row["converged"] == "0", cfd)),
        reference("Extra-Trees", trees; suffix = "_trees")]
    figure = plot_polars(shape, PLOT_RE; alpha = -20:0.25:40, network, references,
        labels = ["LeadingFoil"], title = @sprintf(
            "held-out shape t=%g η=%g κ=%g δ=%g λ=%g, Re=%s", shape.t, shape.eta,
            shape.kappa, shape.delta, shape.lambda, reynolds_text(PLOT_RE)))
    save(file, figure; px_per_unit = 1.5)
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
