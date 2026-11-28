# Prints a markdown inventory of Masure's CFD cases: counts, parameter values, convergence.
# Data: Masure, K. R. G.: Regression Model of Leading Edge Inflatable Kite Profile
#   Aerodynamics. MSc thesis, TU Delft, 2025.
#   https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9
# and Poland, J. A. W., Masure, K. R. G., Cayon, O., Schmehl, R.: Computational
#   aerodynamics for soft-wing kite design. Wind Energy Science 11(11), 4147-4178, 2026.
#   https://doi.org/10.5194/wes-11-4147-2026
include("masure_data.jl")

using Printf

values_of(cases, field) = sort(unique(getfield.(cases, field)))
short(values) = join((@sprintf("%g", v) for v in values), ", ")

function print_inventory(cases)
    println("| Re | t | cases | unique shapes | alphas per shape (min-max) |")
    println("|---|---|---|---|---|")
    for Re in values_of(cases, :Re), t in values_of(cases, :t)
        group = filter(case -> case.Re == Re && case.t == t, cases)
        shapes = Dict{NTuple{5, Float64}, Int}()
        for case in group
            key = (case.eta, case.kappa, case.delta, case.lambda, case.phi)
            shapes[key] = get(shapes, key, 0) + 1
        end
        counts = values(shapes)
        @printf("| %.0e | %g | %d | %d | %d-%d |\n", Re, t, length(group), length(shapes),
            minimum(counts), maximum(counts))
    end
    println()
    for field in (:t, :eta, :kappa, :delta, :lambda, :phi, :alpha)
        println("- `", field, "`: ", short(values_of(cases, field)))
    end
    keys = [(c.Re, c.t, c.eta, c.kappa, c.delta, c.lambda, c.phi, c.alpha) for c in cases]
    println("- duplicate rows (same Re, shape and alpha): ",
        length(keys) - length(unique(keys)))
    println("- non-finite coefficients: ",
        count(c -> !all(isfinite, (c.cl, c.cd, c.cm)), cases))
    println()
    print_convergence(cases)
end

function print_convergence(cases)
    worst = [max(c.cl_res, c.cd_res, c.cm_res) for c in cases]
    println("| largest coefficient residual | cases | share |")
    println("|---|---|---|")
    edges = [0, 1e-4, 1e-3, 1e-2, 1e-1, Inf]
    for i in 1:(length(edges) - 1)
        n = count(r -> edges[i] <= r < edges[i + 1], worst)
        @printf("| %g to %g | %d | %.1f %% |\n", edges[i], edges[i + 1], n,
            100n / length(cases))
    end
    println()
    iterations = getfield.(cases, :iterations)
    println("- iterations: ", short(quantile_points(iterations)),
        " (min, 10, 50, 90 %, max)")
    println("- most common iteration count: ", mode_of(iterations))
    yplus = getfield.(cases, :yplus_max)
    println("- y+ max: ", short(quantile_points(yplus)), " (min, 10, 50, 90 %, max)")
    for field in (:cl, :cd, :cm)
        println("- `", field, "`: ", short(quantile_points(getfield.(cases, field))),
            " (min, 10, 50, 90 %, max)")
    end
    println("- negative cd: ", count(c -> c.cd <= 0, cases))
end

function quantile_points(values)
    sorted = sort(values)
    pick(q) = sorted[clamp(round(Int, q * length(sorted)), 1, length(sorted))]
    return [pick(q) for q in (0, 0.1, 0.5, 0.9, 1)]
end

function mode_of(values)
    counts = Dict{eltype(values), Int}()
    foreach(v -> counts[v] = get(counts, v, 0) + 1, values)
    return argmax(counts)
end

print_inventory(read_masure())
