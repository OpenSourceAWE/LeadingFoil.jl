# Prints a markdown inventory of Masure's CFD cases: counts, parameter values, convergence.
include("masure_data.jl")

using Printf, Statistics

values_of(cases, field) = sort(unique(getfield.(cases, field)))
"The minimum, the 10, 50 and 90 % quantiles and the maximum of `values`, as text."
spread(values) =
    short(quantile(values, (0, 0.1, 0.5, 0.9, 1))) * " (min, 10, 50, 90 %, max)"

"""
    tally(values) -> Dict

How often each of `values` occurs.
"""
function tally(values)
    counts = Dict{eltype(values), Int}()
    foreach(value -> counts[value] = get(counts, value, 0) + 1, values)
    return counts
end

short(values) = join((@sprintf("%g", v) for v in values), ", ")

function print_inventory(cases)
    println("| Re | t | cases | unique shapes | alphas per shape (min-max) |")
    println("|---|---|---|---|---|")
    for Re in values_of(cases, :Re), t in values_of(cases, :t)
        group = filter(case -> case.Re == Re && case.t == t, cases)
        shapes = tally([(c.eta, c.kappa, c.delta, c.lambda, c.phi) for c in group])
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
    println("- iterations: ", spread(iterations))
    println("- most common iteration count: ", argmax(tally(iterations)))
    println("- y+ max: ", spread(getfield.(cases, :yplus_max)))
    for field in (:cl, :cd, :cm)
        println("- `", field, "`: ", spread(getfield.(cases, field)))
    end
    println("- zero or negative cd: ", count(c -> c.cd <= 0, cases))
end

print_inventory(read_masure())
