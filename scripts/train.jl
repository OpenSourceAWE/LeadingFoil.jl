# Trains the LeadingFoil network on Masure's CFD data. Run from the scripts environment:
#   julia --project=scripts -t auto scripts/train.jl [output directory]
# The output directory receives the network and every case tagged with its set.
include("masure_data.jl")

using LeadingFoil
using LeadingFoil: Network, affine, activation, network_input, network_target,
                   network_output, normalised_output, write_network, sigmoid
using LinearAlgebra, Printf, Random, StableRNGs, Statistics

"""
    TrainingSettings

Network size and optimiser settings of one training run.
"""
Base.@kwdef struct TrainingSettings
    "widths of the hidden layers"
    hidden::Vector{Int} = [64, 64, 64, 64]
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
    "stations of the pressure and skin-friction outputs learned beside the coefficients"
    stations::Union{SurfaceStations, Nothing} = nothing
    "weight of all surface outputs together against the coefficient losses"
    surface_weight::Float64 = 1.0
    seed::Int = 1
end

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
    TrainingData

Network inputs, coefficient targets, convergence labels and surface targets at the
stations, one column or entry per case; `NaN` marks a missing target.
"""
struct TrainingData
    inputs::Matrix{Float64}
    targets::Matrix{Float64}
    converged::BitVector
    surfaces::Matrix{Float64}
end

"""
    TrainingData(cases, stations=nothing)

The training data of `cases`, with surface targets at `stations` unless `nothing`.
"""
function TrainingData(cases::AbstractVector{MasureCase}, stations = nothing)
    profile(case) = LEIProfile(case.t, case.eta, case.kappa, case.delta, case.lambda,
        case.phi)
    inputs = reduce(hcat, [network_input(profile(c), c.alpha, c.Re) for c in cases])
    targets = reduce(hcat,
        [converged(c) ? network_target(c.cl, c.cd, c.cm) : fill(NaN, 3) for c in cases])
    stations === nothing &&
        return TrainingData(inputs, targets, converged.(cases), zeros(0, length(cases)))
    surfaces = fill(NaN, 2 * station_count(stations), length(cases))
    Threads.@threads for i in findall(converged, cases)
        surfaces[:, i] = surface_targets(cases[i], stations)
    end
    return TrainingData(inputs, targets, converged.(cases), surfaces)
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
normalising inputs and coefficient outputs by the mean and standard deviation of `data`.
"""
function LeadingFoil.Network(hidden::AbstractVector{<:Integer}, data::TrainingData,
        rng::AbstractRNG)
    layer_sizes = [size(data.inputs, 1); hidden; 4 + size(data.surfaces, 1)]
    pairs = zip(layer_sizes[1:(end - 1)], layer_sizes[2:end])
    weights = [sqrt(6 / (n_in + n_out)) .* (2 .* rand(rng, n_out, n_in) .- 1)
               for (n_in, n_out) in pairs]
    target_mean, target_scale = finite_mean_std(data.targets)
    surface_mean, surface_scale = finite_mean_std(data.surfaces)
    return Network(weights, [zeros(n_out) for (_, n_out) in pairs],
        vec(mean(data.inputs; dims = 2)), vec(std(data.inputs; dims = 2)),
        [target_mean; 0.0; surface_mean], [target_scale; 1.0; surface_scale])
end

"""
    normalised(data, network) -> TrainingData

`data` with its inputs and targets normalised as `network` normalises them.
"""
function normalised(data::TrainingData, network::Network)
    inputs = (data.inputs .- network.input_mean) ./ network.input_scale
    targets = (data.targets .- network.output_mean[1:3]) ./ network.output_scale[1:3]
    surfaces = (data.surfaces .- network.output_mean[5:end]) ./ network.output_scale[5:end]
    return TrainingData(inputs, targets, data.converged, surfaces)
end

huber(x, delta) = abs(x) <= delta ? x^2 / 2 : delta * (abs(x) - delta / 2)
huber_slope(x, delta) = clamp(x, -delta, delta)
swish_slope(z) = (s = sigmoid(z); s * (1 + z * (1 - s)))

"""
    loss_and_slope(output, data, columns, settings) -> (loss, d loss / d output)

Weighted Huber loss on the normalised coefficient and surface outputs of converged cases
plus the weighted cross-entropy of the convergence logit, averaged over the batch.
"""
function loss_and_slope(output, data::TrainingData, columns, settings::TrainingSettings)
    slope = zero(output)
    loss = 0.0
    n = length(columns)
    for (j, column) in enumerate(columns)
        if data.converged[column]
            for k in 1:3
                error = output[k, j] - data.targets[k, column]
                weight = settings.output_weights[k] / n
                loss += weight * huber(error, settings.huber_delta)
                slope[k, j] = weight * huber_slope(error, settings.huber_delta)
            end
        end
        n_surface = size(data.surfaces, 1)
        for k in 1:n_surface
            error = output[4 + k, j] - data.surfaces[k, column]
            isfinite(error) || continue
            weight = settings.surface_weight / (n_surface * n)
            loss += weight * huber(error, settings.huber_delta)
            slope[4 + k, j] = weight * huber_slope(error, settings.huber_delta)
        end
        label = data.converged[column]
        logit = output[4, j]
        loss += settings.confidence_weight *
                (max(logit, 0) - logit * label + log1p(exp(-abs(logit)))) / n
        slope[4, j] = settings.confidence_weight * (sigmoid(logit) - label) / n
    end
    return loss, slope
end

"""
    gradient!(gradients, network, data, columns, settings) -> loss

Back-propagates the batch loss of normalised `data` into `gradients`, a network of the
same shape.
"""
function gradient!(gradients::Network, network::Network, data::TrainingData, columns,
        settings::TrainingSettings)
    activations = [data.inputs[:, columns]]
    affine_outputs = Matrix{Float64}[]
    for i in eachindex(network.weights)
        push!(affine_outputs, affine(network, i, activations[end]))
        push!(activations, activation(network, i, affine_outputs[end]))
    end
    loss, slope = loss_and_slope(activations[end], data, columns, settings)
    for i in reverse(eachindex(network.weights))
        i < length(network.weights) && (slope .*= swish_slope.(affine_outputs[i]))
        mul!(gradients.weights[i], slope, activations[i]')
        gradients.biases[i] .= vec(sum(slope; dims = 2))
        slope = network.weights[i]' * slope
    end
    return loss
end

"""
    coefficient_network(network) -> Network

`network` without its surface outputs: the coefficients and the convergence logit.
"""
function coefficient_network(network::Network)
    kept = 1:4
    return Network([network.weights[1:(end - 1)]; [network.weights[end][kept, :]]],
        [network.biases[1:(end - 1)]; [network.biases[end][kept]]], network.input_mean,
        network.input_scale, network.output_mean[kept], network.output_scale[kept])
end

parameters(network::Network) = [network.weights; network.biases]

"""
    train(data, settings; every_100_epochs = (epoch, network) -> nothing) -> Network

Trains a network on `data` with AdamW and a cosine learning-rate decay, calling
`every_100_epochs` with the network so far.
"""
function train(training_data::TrainingData, settings::TrainingSettings;
        every_100_epochs = (epoch, network) -> nothing)
    rng = StableRNG(settings.seed)
    network = Network(settings.hidden, training_data, rng)
    gradients = Network(settings.hidden, training_data, rng)
    data = normalised(training_data, network)
    first_moments = zero.(parameters(network))
    second_moments = zero.(parameters(network))
    beta1, beta2 = 0.9, 0.999
    n_samples = size(data.inputs, 2)
    batches_per_epoch = cld(n_samples, settings.batch_size)
    total_steps = settings.epochs * batches_per_epoch
    step = 0
    for epoch in 1:settings.epochs
        order = randperm(rng, n_samples)
        for batch in Iterators.partition(order, settings.batch_size)
            step += 1
            gradient!(gradients, network, data, batch, settings)
            progress = step / total_steps
            rate = settings.final_rate + (settings.initial_rate - settings.final_rate) *
                                         (1 + cospi(progress)) / 2
            for (value, slope, m, v) in zip(parameters(network), parameters(gradients),
                first_moments, second_moments)
                @. m = beta1 * m + (1 - beta1) * slope
                @. v = beta2 * v + (1 - beta2) * slope^2
                @. value -= rate * ((m / (1 - beta1^step)) /
                                    (sqrt(v / (1 - beta2^step)) + 1e-8) +
                                    settings.weight_decay * value)
            end
        end
        epoch % 100 == 0 && every_100_epochs(epoch, network)
    end
    return network
end

"""
    held_out_errors(network, cases) -> NamedTuple

Mean absolute errors of `cl`, `cd` and `cm` over the converged `cases`, and the share of
all cases whose convergence the network classifies correctly.
"""
function held_out_errors(network::Network, cases::AbstractVector{MasureCase})
    data = TrainingData(cases)
    output = network_output(network, data.inputs)
    ok = data.converged
    cl = output[1, ok]
    cd = exp.(output[2, ok])
    cm = output[3, ok]
    truth = cases[ok]
    return (cl = mean(abs, cl .- getfield.(truth, :cl)),
        cd = mean(abs, cd .- getfield.(truth, :cd)),
        log_cd = mean(abs, log.(cd) .- log.(getfield.(truth, :cd))),
        cm = mean(abs, cm .- getfield.(truth, :cm)),
        convergence = mean((output[4, :] .> 0) .== ok), n = length(truth))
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

function main(output_dir = joinpath(@__DIR__, "..", "output");
        settings = TrainingSettings())
    mkpath(output_dir)
    cases = training_cases()
    split = split_shapes(cases)
    write_cases(joinpath(output_dir, "cases.csv"), cases, split)
    in_set(set) = filter(c -> split[shape_key(c)] == set, cases)
    validation = in_set(:validation)
    report(epoch, network) = print_errors("epoch $epoch validation",
        held_out_errors(network, validation))
    seconds = @elapsed network = train(TrainingData(in_set(:train)), settings;
        every_100_epochs = report)
    write_network(joinpath(output_dir, "network.toml"), coefficient_network(network))
    @printf("trained %s in %.0f s\n", settings.hidden, seconds)
    for set in (:train, :validation), Re in (1e6, 5e6, 2e7)
        cases_at_Re = filter(c -> c.Re == Re, in_set(set))
        print_errors("$set Re=$Re", held_out_errors(network, cases_at_Re))
    end
    return network
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
