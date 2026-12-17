# Prints a markdown inventory of Masure's CFD cases: counts, parameter values, convergence.
include("masure_data.jl")

using Printf, Statistics

values_of(cases, field) = sort(unique(getfield.(cases, field)))

"""
    spread(values) -> String

The minimum, the 10, 50 and 90 % quantiles and the maximum of the finite `values`.
"""
spread(values) = short(quantile(filter(isfinite, values), (0, 0.1, 0.5, 0.9, 1))) *
                 " (min, 10, 50, 90 %, max)"

"""
    tally(values) -> Dict

How often each of `values` occurs.
"""
function tally(values)
    counts = Dict{eltype(values), Int}()
    foreach(value -> counts[value] = get(counts, value, 0) + 1, values)
    return counts
end

short(values) = join((@sprintf("%g", value) for value in values), ", ")

function print_inventory(cases)
    println("| Re | t | cases | unique shapes | alphas per shape (min-max) |")
    println("|---|---|---|---|---|")
    for Re in values_of(cases, :Re), t in values_of(cases, :t)
        group = filter(case -> case.Re == Re && case.t == t, cases)
        shapes = tally([(case.eta, case.kappa, case.delta, case.lambda, case.phi)
                        for case in group])
        counts = values(shapes)
        @printf("| %.0e | %g | %d | %d | %d-%d |\n", Re, t, length(group), length(shapes),
            minimum(counts), maximum(counts))
    end
    println()
    for field in (:t, :eta, :kappa, :delta, :lambda, :phi, :alpha)
        println("- `", field, "`: ", short(values_of(cases, field)))
    end
    keys = [(case.Re, case.t, case.eta, case.kappa, case.delta, case.lambda, case.phi,
                case.alpha) for case in cases]
    println("- duplicate rows (same Re, shape and alpha): ",
        length(keys) - length(unique(keys)))
    println("- non-finite coefficients: ",
        count(case -> !all(isfinite, (case.cl, case.cd, case.cm)), cases))
    println()
    print_convergence(cases)
end

function print_convergence(cases)
    worst = [max(case.cl_res, case.cd_res, case.cm_res) for case in cases]
    println("| largest coefficient residual | cases | share |")
    println("|---|---|---|")
    edges = [0, 1e-4, 1e-3, 1e-2, 1e-1, Inf]
    for i in 1:(length(edges) - 1)
        n = count(residual -> edges[i] <= residual < edges[i + 1], worst)
        @printf("| %g to %g | %d | %.1f %% |\n", edges[i], edges[i + 1], n,
            100n / length(cases))
    end
    println()
    iterations = getfield.(cases, :iterations)
    println("- iterations: ", spread(iterations))
    println("- most common iteration count: ", argmax(tally(iterations)))
    println("- y+ max: ", spread(getfield.(cases, :yplus_max)))
    for field in (:cl, :cd, :cm)
        println("- `", field, "`: ", spread(getfield.(cases, field)))
    end
    println("- zero or negative cd: ", count(case -> case.cd <= 0, cases))
end

print_inventory(read_masure())
