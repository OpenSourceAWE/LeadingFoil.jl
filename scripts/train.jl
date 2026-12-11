# Trains the LeadingFoil network on Masure's CFD data. Run from the scripts environment:
#   julia --project=scripts -t auto scripts/train.jl [output directory]
# The output directory receives the network and every case tagged with its set.
include("masure_data.jl")

using LeadingFoil
using LeadingFoil: Network, network_input, network_target, network_output,
                   normalised_output, write_network
using DifferentiationInterface, Printf, Random, StableRNGs, Statistics
import Optimisers, Zygote

"""
    TrainingSettings

Network size and optimiser settings of one training run.
"""
Base.@kwdef struct TrainingSettings
    "widths of the hidden layers"
    hidden::Vector{Int} = [128, 128, 128, 128]
    epochs::Int = 1000
    batch_size::Int = 512
    "learning rate at the start, decaying along a cosine to `final_rate`"
    initial_rate::Float64 = 2e-3
    final_rate::Float64 = 1e-5
    "decoupled weight decay per step, relative to the learning rate"
    weight_decay::Float64 = 1e-5
    "transition width of the Huber loss on the normalised coefficient outputs"
    huber_delta::Float64 = 0.05
    "weights of the `cl`, `ln cd` and `cm` losses"
    output_weights::Vector{Float64} = [1.0, 3.0, 1.0]
    "weight of the convergence cross-entropy against the coefficient losses"
    confidence_weight::Float64 = 0.05
    "whether the network also learns the surface pressure at the stations"
    pressure::Bool = true
    "weight of all pressure outputs together against the coefficient losses"
    pressure_weight::Float64 = 1.0
    "angle [deg] between the CFD's last angle of attack and the first post-stall point"
    post_stall_gap::Float64 = 4.0
    "angle [deg] over which a post-stall curve's offset to the last CFD values decays by e"
    post_stall_decay::Float64 = 6.0
    "post-stall points per polar on each side within 20° past the gap"
    post_stall_near::Int = 4
    "post-stall points per polar over the rest of the circle"
    post_stall_far::Int = 4
    "loss weight of a post-stall point against a converged CFD case"
    post_stall_weight::Float64 = 0.1
    "angle [deg] past the CFD's last angle of attack over which the convergence label falls"
    confidence_width::Float64 = 3.0
    "points per polar on each side inside the post-stall gap, with a convergence label only"
    edge_points::Int = 2
    "gap [deg] between neighbouring converged CFD angles past which a point is interpolated"
    interpolation_gap::Float64 = 1.5
    "loss weight of an interpolated point against a converged CFD case"
    interpolation_weight::Float64 = 0.3
    seed::Int = 1
end

"""
    TrainingSettings(settings; changes...)

`settings` with the fields named in `changes` replaced.
"""
TrainingSettings(settings::TrainingSettings; changes...) = TrainingSettings(;
    (name => getfield(settings, name) for name in fieldnames(TrainingSettings))...,
    changes...)

"""
    converged(case)

Whether the CFD case stopped on its residual criterion before the iteration cap, with a
positive drag coefficient.
"""
converged(case::MasureCase) = case.iterations < 5001 && case.cd > 0

shape_key(case::MasureCase) = (case.t, case.eta, case.kappa, case.delta, case.lambda)

"""
    split_shapes(cases; test=0.15, validation=0.1, seed=42) -> Dict(shape => set)

Assigns each profile shape, with all its angles of attack and Reynolds numbers, to one set:
`:train`, `:validation` or `:test`.
"""
function split_shapes(cases; test = 0.15, validation = 0.1, seed = 42)
    shapes = shuffle(StableRNG(seed), sort(unique(shape_key.(cases))))
    n_test, n_validation = round(Int, test * length(shapes)),
                           round(Int, validation * length(shapes))
    set(i) = i <= n_test ? :test : i <= n_test + n_validation ? :validation : :train
    return Dict(shape => set(i) for (i, shape) in enumerate(shapes))
end

"""
    polars(cases) -> Dict((shape, Re) => cases)

The cases grouped into one polar per profile shape and Reynolds number.
"""
function polars(cases)
    groups = Dict{Tuple{NTuple{5, Float64}, Float64}, Vector{MasureCase}}()
    for case in cases
        push!(get!(groups, (shape_key(case), case.Re), MasureCase[]), case)
    end
    return groups
end

profile(case::MasureCase) = LEIProfile(case.t, case.eta, case.kappa, case.delta,
    case.lambda, case.phi)

"""
    TrainingData

Network inputs, coefficient targets, their loss weights (zero where a sample has no
targets), convergence labels in [0, 1] and pressure targets at the stations, one column or
entry per sample; `NaN` marks a missing target.
"""
struct TrainingData
    inputs::Matrix{Float64}
    targets::Matrix{Float64}
    weights::Vector{Float64}
    convergence::Vector{Float64}
    pressures::Matrix{Float64}
end

"""
    TrainingData(cases; pressure=false)

The training data of `cases`, with their pressure at the stations when `pressure`.
"""
function TrainingData(cases::AbstractVector{MasureCase}; pressure = false)
    inputs = reduce(hcat, [network_input(profile(c), c.alpha, c.Re) for c in cases])
    targets = reduce(hcat,
        [converged(c) ? network_target(c.cl, c.cd, c.cm) : fill(NaN, 3) for c in cases])
    pressures = fill(NaN, pressure_rows(pressure), length(cases))
    if pressure
        Threads.@threads for i in findall(converged, cases)
            pressures[:, i] = pressure_targets(cases[i])
        end
    end
    labels = Float64.(converged.(cases))
    return TrainingData(inputs, targets, labels, labels, pressures)
end

pressure_rows(pressure::Bool) = pressure ? LeadingFoil.PRESSURE_OUTPUTS : 0

Base.vcat(a::TrainingData, b::TrainingData) = TrainingData([a.inputs b.inputs],
    [a.targets b.targets], [a.weights; b.weights], [a.convergence; b.convergence],
    [a.pressures b.pressures])

Base.getindex(data::TrainingData, columns) = TrainingData(data.inputs[:, columns],
    data.targets[:, columns], data.weights[columns], data.convergence[columns],
    data.pressures[:, columns])

"""
    joined_post_stall(alpha, polar, decay) -> [cl, ln cd, cm]

Truong's post-stall coefficients at `alpha` [deg], offset to meet the first and last
converged CFD cases of `polar`, each offset decaying by e every `decay` degrees away.
"""
function joined_post_stall(alpha, polar::AbstractVector{MasureCase}, decay)
    target(a) = network_target(post_stall_coefficients(a, first(polar).Re)...)
    converged_cases = filter(converged, polar)
    low, high = argmin(c -> c.alpha, converged_cases), argmax(c -> c.alpha, converged_cases)
    joined = target(alpha)
    for (case, distance) in ((high, mod(alpha - high.alpha, 360)),
        (low, mod(low.alpha - alpha, 360)))
        offset = network_target(case.cl, case.cd, case.cm) .- target(case.alpha)
        joined .+= offset .* exp(-distance / decay)
    end
    return joined
end

"""
    post_stall_angles(rng, edges, settings) -> Vector{Float64}

Random angles of attack [deg] past the CFD's `edges` and the gap: `post_stall_near` on
each side within 20° of the gap, and `post_stall_far` over the rest of the circle.
"""
function post_stall_angles(rng::AbstractRNG, edges, settings::TrainingSettings)
    low, high = edges.low - settings.post_stall_gap, edges.high + settings.post_stall_gap
    near = 20.0
    far_start, far_length = high + near, low - near + 360 - (high + near)
    angles = [high .+ near .* rand(rng, settings.post_stall_near);
              low .- near .* rand(rng, settings.post_stall_near);
              far_start .+ far_length .* rand(rng, settings.post_stall_far)]
    return rem.(angles, 360, RoundNearest)
end

"""
    edge_label(alpha, polar, edges, width)

Convergence label at `alpha` [deg] past the CFD's angles `edges`: the convergence of the
`polar`'s case at the nearer edge times exp(-(distance / `width`)²).
"""
function edge_label(alpha, polar, edges, width)
    past_high, past_low = mod(alpha - edges.high, 360), mod(edges.low - alpha, 360)
    distance, edge = past_high < past_low ? (past_high, edges.high) : (past_low, edges.low)
    index = findfirst(c -> c.alpha == edge, polar)
    isnothing(index) && return 0.0
    return converged(polar[index]) * exp(-(distance / width)^2)
end

"""
    post_stall_data(cases, settings, rng) -> TrainingData

Training points past the CFD of every polar in `cases` with a converged case, each with
its [`edge_label`](@ref) and without pressure targets: post-stall points on Truong's model
joined to that polar, and `edge_points` per side inside the post-stall gap with the label
alone.
"""
function post_stall_data(cases::AbstractVector{MasureCase}, settings::TrainingSettings,
        rng::AbstractRNG)
    edges = NamedTuple{(:low, :high)}(extrema(c -> c.alpha, cases))
    gap = settings.post_stall_gap
    inputs, targets = Vector{Float64}[], Vector{Float64}[]
    weights, labels = Float64[], Float64[]
    groups = polars(cases)
    for key in sort(collect(keys(groups)))
        polar = groups[key]
        any(converged, polar) || continue
        post_stall = post_stall_angles(rng, edges, settings)
        edge = [edges.high .+ gap .* rand(rng, settings.edge_points);
                edges.low .- gap .* rand(rng, settings.edge_points)]
        for alpha in [post_stall; edge]
            push!(inputs, network_input(profile(first(polar)), alpha, first(polar).Re))
            push!(labels, edge_label(alpha, polar, edges, settings.confidence_width))
        end
        append!(targets, [joined_post_stall(alpha, polar, settings.post_stall_decay)
                          for alpha in post_stall])
        append!(targets, fill(fill(NaN, 3), length(edge)))
        append!(weights, fill(settings.post_stall_weight, length(post_stall)))
        append!(weights, zeros(length(edge)))
    end
    return TrainingData(reduce(hcat, inputs), reduce(hcat, targets), weights, labels,
        fill(NaN, pressure_rows(settings.pressure), length(inputs)))
end

"""
    shape_preserving_slopes(x, y) -> Vector

Slopes at the knots `x` of the monotone piecewise-cubic Hermite interpolant of `y`
(Fritsch and Butland): zero at a local extremum, so it never overshoots its data.
"""
function shape_preserving_slopes(x, y)
    secants = diff(y) ./ diff(x)
    slopes = [first(secants); zeros(length(x) - 2); last(secants)]
    for k in 2:(length(x) - 1)
        secants[k - 1] * secants[k] > 0 || continue
        left, right = x[k] - x[k - 1], x[k + 1] - x[k]
        w1, w2 = 2right + left, right + 2left
        slopes[k] = (w1 + w2) / (w1 / secants[k - 1] + w2 / secants[k])
    end
    return slopes
end

"""
    hermite(x, y, slopes, k, xi)

The cubic Hermite interpolant on the knots `x` with values `y` and `slopes` at `xi`,
inside the interval between knots `k` and `k + 1`.
"""
function hermite(x, y, slopes, k, xi)
    h = x[k + 1] - x[k]
    t = (xi - x[k]) / h
    return (2t^3 - 3t^2 + 1) * y[k] + (t^3 - 2t^2 + t) * h * slopes[k] +
           (3t^2 - 2t^3) * y[k + 1] + (t^3 - t^2) * h * slopes[k + 1]
end

"""
    interpolated_data(cases, settings, rng) -> TrainingData

One training point at a random angle inside every gap wider than `interpolation_gap`
between neighbouring converged CFD angles of each polar of `cases`, its `cl`, `ln cd` and
`cm` on the shape-preserving interpolant of [`shape_preserving_slopes`](@ref) through
that polar's converged cases; labelled converged, without pressure targets.
"""
function interpolated_data(cases::AbstractVector{MasureCase}, settings::TrainingSettings,
        rng::AbstractRNG)
    inputs, targets = Vector{Float64}[], Vector{Float64}[]
    groups = polars(cases)
    for key in sort(collect(keys(groups)))
        polar = sort(groups[key]; by = c -> c.alpha)
        knots = findall(converged, polar)
        length(knots) < 3 && continue
        alphas = [polar[i].alpha for i in knots]
        values = reduce(hcat, [network_target(polar[i].cl, polar[i].cd, polar[i].cm)
                               for i in knots])
        slopes = [shape_preserving_slopes(alphas, row) for row in eachrow(values)]
        for k in 1:(length(knots) - 1)
            knots[k + 1] == knots[k] + 1 || continue
            alphas[k + 1] - alphas[k] > settings.interpolation_gap || continue
            alpha = alphas[k] + (alphas[k + 1] - alphas[k]) * rand(rng)
            push!(inputs, network_input(profile(first(polar)), alpha, first(polar).Re))
            push!(targets, [hermite(alphas, values[row, :], slopes[row], k, alpha)
                            for row in 1:3])
        end
    end
    n = length(inputs)
    return TrainingData(reduce(hcat, inputs), reduce(hcat, targets),
        fill(settings.interpolation_weight, n), ones(n),
        fill(NaN, pressure_rows(settings.pressure), n))
end

"""
    training_data(cases, settings) -> TrainingData

The training data of `cases`, in their order, followed by their post-stall points and,
where `interpolation_weight` is positive, their interpolated points.
"""
function training_data(cases::AbstractVector{MasureCase}, settings::TrainingSettings)
    rng = StableRNG(settings.seed)
    data = vcat(TrainingData(cases; settings.pressure),
        post_stall_data(cases, settings, rng))
    settings.interpolation_weight > 0 || return data
    return vcat(data, interpolated_data(cases, settings, rng))
end

"""
    finite_mean_std(values) -> (mean, std)

Mean and standard deviation of each row of `values` over its finite entries.
"""
function finite_mean_std(values::AbstractMatrix)
    rows = [filter(isfinite, row) for row in eachrow(values)]
    return mean.(rows), std.(rows)
end

"""
    Network(hidden, data, rng)

A network with Glorot-uniform weights, zero biases and the `hidden` layer widths,
normalising inputs, coefficient and pressure outputs by the mean and standard deviation
of `data`, the coefficients over its converged cases.
"""
function LeadingFoil.Network(hidden::AbstractVector{<:Integer}, data::TrainingData,
        rng::AbstractRNG)
    layer_sizes = [size(data.inputs, 1); hidden; 4 + size(data.pressures, 1)]
    pairs = zip(layer_sizes[1:(end - 1)], layer_sizes[2:end])
    weights = [sqrt(6 / (n_in + n_out)) .* (2 .* rand(rng, n_out, n_in) .- 1)
               for (n_in, n_out) in pairs]
    target_mean, target_scale = finite_mean_std(data.targets[:, data.convergence .== 1])
    pressure_mean, pressure_scale = finite_mean_std(data.pressures)
    return Network(weights, [zeros(n_out) for (_, n_out) in pairs],
        vec(mean(data.inputs; dims = 2)), vec(std(data.inputs; dims = 2)),
        [target_mean; 0.0; pressure_mean], [target_scale; 1.0; pressure_scale])
end

"""
    NormalisedData

Inputs and targets of every network output normalised as a network normalises them, one
column per sample, with the weight of each target's Huber loss: zero where the target is
missing. The convergence row holds the label and no Huber weight.
"""
struct NormalisedData
    inputs::Matrix{Float64}
    targets::Matrix{Float64}
    huber_weights::Matrix{Float64}
end

"""
    NormalisedData(data, network, settings)

`data` normalised as `network` normalises it, with the loss weights of `settings`.
"""
function NormalisedData(data::TrainingData, network::Network, settings::TrainingSettings)
    n_pressure, n_samples = size(data.pressures)
    targets = ([data.targets; data.convergence'; data.pressures] .- network.output_mean) ./
              network.output_scale
    huber_weights = [settings.output_weights * data.weights'; zeros(1, n_samples);
                     fill(settings.pressure_weight / n_pressure, n_pressure, n_samples)]
    missing_target = .!isfinite.(targets)
    huber_weights[missing_target] .= 0
    targets[missing_target] .= 0
    inputs = (data.inputs .- network.input_mean) ./ network.input_scale
    return NormalisedData(inputs, targets, huber_weights)
end

huber(x, delta) = abs(x) <= delta ? x^2 / 2 : delta * (abs(x) - delta / 2)
cross_entropy(logit, label) = max(logit, 0) - logit * label + log1p(exp(-abs(logit)))

"""
    loss_terms(network, batch, settings) -> (coefficients, convergence)

Means over the samples of `batch` of the weighted Huber losses of the coefficient and
pressure outputs of `network`, and of the cross-entropy of its convergence logit.
"""
function loss_terms(network::Network, batch::NormalisedData,
        settings::TrainingSettings)
    output = normalised_output(network, batch.inputs)
    errors = output .- batch.targets
    huber_loss = sum(batch.huber_weights .* huber.(errors, settings.huber_delta))
    convergence_loss = sum(cross_entropy.(output[4, :], batch.targets[4, :]))
    n_samples = size(output, 2)
    return (coefficients = huber_loss / n_samples, convergence = convergence_loss / n_samples)
end

"""
    batch_loss(network, batch, settings)

The training loss of `network` on `batch`: its [`loss_terms`](@ref), the convergence term
weighted by `confidence_weight`.
"""
function batch_loss(network::Network, batch::NormalisedData, settings::TrainingSettings)
    terms = loss_terms(network, batch, settings)
    return terms.coefficients + settings.confidence_weight * terms.convergence
end

"""
    getindex(data::NormalisedData, columns)

The samples of `data` in `columns`.
"""
Base.getindex(data::NormalisedData, columns) = NormalisedData(data.inputs[:, columns],
    data.targets[:, columns], data.huber_weights[:, columns])

"""
    train(data, settings; checkpoint=(epoch, network) -> nothing, every=20) -> Network

Trains a network on `data` with AdamW and a cosine learning-rate decay, its gradients
by Zygote, calling `checkpoint` with the network so far every `every` epochs.
"""
function train(training_data::TrainingData, settings::TrainingSettings;
        checkpoint = (epoch, network) -> nothing, every = 20)
    rng = StableRNG(settings.seed)
    network = Network(settings.hidden, training_data, rng)
    data = NormalisedData(training_data, network, settings)
    # the normalisation gets no gradient, so the optimiser leaves it as it is
    optimiser = Optimisers.setup(Optimisers.AdamW(settings.initial_rate, (0.9, 0.999),
        settings.weight_decay), network)
    n_samples = size(data.inputs, 2)
    total_steps = settings.epochs * cld(n_samples, settings.batch_size)
    step = 0
    for epoch in 1:settings.epochs
        for batch in Iterators.partition(randperm(rng, n_samples), settings.batch_size)
            step += 1
            slopes = gradient(batch_loss, AutoZygote(), network, Constant(data[batch]),
                Constant(settings))
            rate = settings.final_rate + (settings.initial_rate - settings.final_rate) *
                                         (1 + cospi(step / total_steps)) / 2
            Optimisers.adjust!(optimiser, rate)
            optimiser, network = Optimisers.update!(optimiser, network, slopes)
        end
        epoch % every == 0 && checkpoint(epoch, network)
    end
    return network
end

"""
    batched_output(network, inputs; batch_size=8192)

[`network_output`](@ref) for the columns of `inputs`, evaluated `batch_size` at a time.
"""
batched_output(network::Network, inputs::AbstractMatrix; batch_size = 8192) =
    reduce(hcat, [network_output(network, inputs[:, columns])
                  for columns in Iterators.partition(axes(inputs, 2), batch_size)])

"""
    held_out_errors(network, data::TrainingData) -> NamedTuple

Mean absolute errors of `cl`, `cd`, `ln cd` and `cm` over the converged cases of `data`, of
the pressure coefficients over its stations (`NaN` without them), and the share of all
cases whose convergence the network classifies correctly.
"""
function held_out_errors(network::Network, data::TrainingData)
    output = batched_output(network, data.inputs)
    ok = data.convergence .== 1
    coefficient_error(row) = abs.(output[row, ok] .- data.targets[row, ok])
    pressure = isempty(data.pressures) ? [NaN] :
               filter(isfinite, abs.(output[5:end, :] .- data.pressures))
    return (cl = mean(coefficient_error(1)),
        cd = mean(abs, exp.(output[2, ok]) .- exp.(data.targets[2, ok])),
        log_cd = mean(coefficient_error(2)), cm = mean(coefficient_error(3)),
        cp = mean(pressure),
        convergence = mean((output[4, :] .> 0) .== ok), n = count(ok))
end

held_out_errors(network::Network, cases::AbstractVector{MasureCase}) =
    held_out_errors(network, TrainingData(cases))

"""
    snapshot(network) -> Network

A copy of `network` that its further training leaves as it is.
"""
snapshot(network::Network) = Network(copy.(network.weights), copy.(network.biases),
    network.input_mean, network.input_scale, network.output_mean, network.output_scale)

"""
    train_with_validation(training, validation, settings; every=20)
        -> (network, history)

Trains on the cases `training` and returns the network of the checkpoint, one every
`every` epochs, with the lowest coefficient and pressure loss on the cases `validation`,
and a table of both [`loss_terms`](@ref) there and the [`held_out_errors`](@ref) on the
CFD of both sets at each checkpoint.
"""
function train_with_validation(training::AbstractVector{MasureCase},
        validation::AbstractVector{MasureCase}, settings::TrainingSettings; every = 20)
    data = training_data(training, settings)
    checkpoints = Pair{Int, Network{Float64}}[]
    train(data, settings; every,
        checkpoint = (epoch, network) -> push!(checkpoints, epoch => snapshot(network)))
    training_cfd = data[eachindex(training)]
    validation_cfd = TrainingData(validation; settings.pressure)
    history = [(; epoch, validation_loss = loss_terms(network,
                    NormalisedData(validation_cfd, network, settings), settings),
                   train = held_out_errors(network, training_cfd),
                   validation = held_out_errors(network, validation_cfd))
               for (epoch, network) in checkpoints]
    best = argmin([row.validation_loss.coefficients for row in history])
    return last(checkpoints[best]), history
end

"""
    write_history(file, history)

Writes the table of [`train_with_validation`](@ref) to CSV, one row per checkpoint.
"""
function write_history(file, history)
    keys = (:cl, :cd, :cm, :cp, :convergence)
    open(file, "w") do io
        println(io, join(["epoch"; "validation_coefficient_loss";
                "validation_convergence_loss";
                ["$(set)_$key" for set in (:train, :validation) for key in keys]], ','))
        for row in history
            println(io, join((row.epoch, row.validation_loss...,
                    (getfield(getfield(row, set), key)
                     for set in (:train, :validation) for key in keys)...), ','))
        end
    end
end

"""
    largest_fall(values) -> Float64

The largest amount by which `values` fall below an earlier entry; zero where they never do.
"""
function largest_fall(values)
    peak, fall = -Inf, 0.0
    for value in values
        peak = max(peak, value)
        fall = max(fall, peak - value)
    end
    return fall
end

"""
    lift_wiggle(network, cases; low=-10, high=10, step=0.1) -> Vector{Float64}

For each polar of `cases`, the largest fall of the network's `cl` on angles `step` [deg]
apart between neighbouring converged CFD angles in [`low`, `high`] where the CFD's `cl`
rises.
"""
function lift_wiggle(network::Network, cases::AbstractVector{MasureCase}; low = -10.0,
        high = 10.0, step = 0.1)
    falls = Float64[]
    for polar in values(polars(cases))
        attached = sort(filter(c -> converged(c) && low <= c.alpha <= high, polar);
            by = c -> c.alpha)
        length(attached) < 2 && continue
        shape, Re = profile(first(attached)), first(attached).Re
        fall = 0.0
        for (left, right) in zip(attached[1:(end - 1)], attached[2:end])
            right.cl > left.cl || continue
            lift = [coefficients(shape, alpha, Re; network).cl
                    for alpha in left.alpha:step:right.alpha]
            fall = max(fall, largest_fall(lift))
        end
        push!(falls, fall)
    end
    return falls
end

"""
    largest_deviation(network, polar, angles, decay) -> NTuple{3}

The largest absolute differences in `cl`, `ln cd` and `cm` between [`coefficients`](@ref)
and the joined post-stall curve of `polar` over `angles` [deg].
"""
function largest_deviation(network::Network, polar, angles, decay)
    shape, Re = profile(first(polar)), first(polar).Re
    largest = zeros(3)
    for alpha in angles
        result = coefficients(shape, alpha, Re; network)
        deviation = [result.cl, log(result.cd), result.cm] .-
                    joined_post_stall(alpha, polar, decay)
        largest .= max.(largest, abs.(deviation))
    end
    return Tuple(largest)
end

"""
    post_stall_deviation(network, cases, settings) -> NamedTuple

The median and 90th percentile over the polars of `cases` of [`largest_deviation`](@ref)
at every degree past the CFD, in `cl`, `ln cd` and `cm`.
"""
function post_stall_deviation(network::Network, cases::AbstractVector{MasureCase},
        settings::TrainingSettings)
    low, high = extrema(c -> c.alpha, cases)
    angles = [high:179.0; -180.0:low]
    deviations = [largest_deviation(network, polar, angles, settings.post_stall_decay)
                  for polar in values(polars(cases)) if any(converged, polar)]
    summary(k) = (median = median(getindex.(deviations, k)),
        p90 = quantile(getindex.(deviations, k), 0.9))
    return (cl = summary(1), log_cd = summary(2), cm = summary(3), n = length(deviations))
end

"""
    stall_difference(network, cases; step=0.1) -> NamedTuple

For each polar of `cases`, the network's largest `cl` at positive angle on a grid `step`
[deg] apart up to the last converged CFD angle, and its angle, minus the CFD's `cl_max` and
stall angle [deg]: their medians, and the 90th percentiles of their magnitudes.
"""
function stall_difference(network::Network, cases::AbstractVector{MasureCase}; step = 0.1)
    differences = NTuple{2, Float64}[]
    for polar in values(polars(cases))
        positive = filter(c -> converged(c) && c.alpha >= 0, polar)
        length(positive) < 2 && continue
        cfd_cl_max, peak = findmax(c -> c.cl, positive)
        shape, Re = profile(first(positive)), first(positive).Re
        angles = 0.0:step:maximum(c -> c.alpha, positive)
        cl_max, i = findmax(alpha -> coefficients(shape, alpha, Re; network).cl, angles)
        push!(differences, (cl_max - cfd_cl_max, angles[i] - positive[peak].alpha))
    end
    summary(k) = (median = median(getindex.(differences, k)),
        p90 = quantile(abs.(getindex.(differences, k)), 0.9))
    return (cl_max = summary(1), alpha = summary(2), n = length(differences))
end

"""
    training_cases(root) -> Vector{MasureCase}

Every case except the flat profiles the generator substitutes when `kappa < t/2`.
"""
training_cases(root = "/home/agent/data/masure_cfd") =
    filter(c -> c.phi > 0, read_masure(root))

"""
    write_cases(file, cases, split)

Writes every case with its set to CSV, the input of `extra_trees.py`.
"""
function write_cases(file, cases, split)
    open(file, "w") do io
        println(io, "Re,t,eta,kappa,delta,lambda,phi,alpha,cl,cd,cm,converged,set")
        for c in cases
            println(io, join((c.Re, c.t, c.eta, c.kappa, c.delta, c.lambda, c.phi, c.alpha,
                    c.cl, c.cd, c.cm, Int(converged(c)), split[shape_key(c)]), ','))
        end
    end
end

function print_errors(label, errors)
    @printf("%-28s cl %.4f  cd %.5f  ln cd %.4f  cm %.4f  convergence %.3f  (n = %d)\n",
        label, errors.cl, errors.cd, errors.log_cd, errors.cm, errors.convergence, errors.n)
end

function print_wiggle(label, falls)
    @printf("%-28s lift falls between rising CFD angles > 0.005 / 0.02: %d / %d  \
             mean %.4f  (%d polars)\n", label, count(>(0.005), falls),
        count(>(0.02), falls), mean(falls), length(falls))
end

function print_deviation(label, deviation)
    @printf("%-28s post-stall deviation median / p90: cl %.3f / %.3f  ln cd %.3f / %.3f  \
             cm %.3f / %.3f  (%d polars)\n", label, deviation.cl..., deviation.log_cd...,
        deviation.cm..., deviation.n)
end

function print_stall(label, stall)
    @printf("%-28s network - CFD median / |p90|: cl_max %+.3f / %.3f  \
             stall angle %+.1f / %.1f deg  (%d polars)\n", label, stall.cl_max...,
        stall.alpha..., stall.n)
end

function main(output_dir = joinpath(@__DIR__, "..", "output");
        settings = TrainingSettings())
    mkpath(output_dir)
    cases = training_cases()
    split = split_shapes(cases)
    write_cases(joinpath(output_dir, "cases.csv"), cases, split)
    in_set(set) = filter(c -> split[shape_key(c)] == set, cases)
    seconds = @elapsed network, history = train_with_validation(in_set(:train),
        in_set(:validation), settings)
    write_network(joinpath(output_dir, "network.toml"), network)
    write_history(joinpath(output_dir, "history.csv"), history)
    @printf("trained %s in %.0f s\n", settings.hidden, seconds)
    for set in (:train, :validation)
        for Re in (1e6, 5e6, 2e7)
            cases_at_Re = filter(c -> c.Re == Re, in_set(set))
            print_errors("$set Re=$Re", held_out_errors(network, cases_at_Re))
        end
        errors = held_out_errors(network, TrainingData(in_set(set); settings.pressure))
        print_errors("$set", errors)
        @printf("%-28s cp %.4f\n", set, errors.cp)
        print_wiggle("$set", lift_wiggle(network, in_set(set)))
        print_deviation("$set", post_stall_deviation(network, in_set(set), settings))
        print_stall("$set", stall_difference(network, in_set(set)))
    end
    return network
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
