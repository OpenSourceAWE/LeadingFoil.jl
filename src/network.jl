"""
    Network{T}

Fully connected network with swish activations between its layers and a linear output,
evaluated on inputs and outputs normalised by the means and scales of its training data.
"""
struct Network{T <: AbstractFloat}
    "weight matrix of each layer, outputs × inputs"
    weights::Vector{Matrix{T}}
    "bias vector of each layer"
    biases::Vector{Vector{T}}
    "training-data mean of each input"
    input_mean::Vector{T}
    "training-data standard deviation of each input"
    input_scale::Vector{T}
    "mean the normalised outputs are shifted back by"
    output_mean::Vector{T}
    "scale the normalised outputs are multiplied back by"
    output_scale::Vector{T}
end

"""
    sigmoid(x)

The logistic function, `1 / (1 + exp(-x))`, with finite derivatives for every finite `x`.
"""
sigmoid(x) = x >= 0 ? 1 / (1 + exp(-x)) : exp(x) / (1 + exp(x))

"""
    swish(x)

`x * sigmoid(x)`, the activation between layers.
"""
swish(x) = x * sigmoid(x)

"""
    affine(network, i, input)

`W * input .+ b` of layer `i`, for a vector `input` or a matrix with one column per sample.
"""
affine(network::Network, i::Integer, input::AbstractVecOrMat) =
    network.weights[i] * input .+ network.biases[i]

"""
    activation(network, i, affine_output)

`swish` applied to the affine output of every layer but the last, which stays linear.
"""
activation(network::Network, i::Integer, affine_output) =
    i == length(network.weights) ? affine_output : swish.(affine_output)

"""
    normalised_output(network, normalised_input)

The layers' output for an input already normalised, before the outputs are scaled back.
"""
function normalised_output(network::Network, input::AbstractVecOrMat)
    for i in eachindex(network.weights)
        input = activation(network, i, affine(network, i, input))
    end
    return input
end

"""
    network_output(network, input)

The network's output for `input`, a vector or a matrix with one column per sample.
"""
function network_output(network::Network, input::AbstractVecOrMat)
    normalised_input = (input .- network.input_mean) ./ network.input_scale
    return network.output_mean .+
           network.output_scale .* normalised_output(network, normalised_input)
end

"""
    read_network(file) -> Network{Float64}

The network stored in the TOML `file` by [`write_network`](@ref).
"""
function read_network(file::AbstractString)
    stored = TOML.parsefile(file)
    layers = stored["layers"]
    weights = [permutedims(reduce(hcat, Vector{Float64}.(layer["weights"])))
               for layer in layers]
    biases = [Vector{Float64}(layer["biases"]) for layer in layers]
    scaling = [Vector{Float64}(stored["scaling"][key])
               for key in ("input_mean", "input_scale", "output_mean", "output_scale")]
    return Network(weights, biases, scaling...)
end

"""
    write_network(file, network)

Store `network` as TOML: one table per layer with its weights row by row, and the
normalisation of its inputs and outputs.
"""
function write_network(file::AbstractString, network::Network)
    layers = [Dict("weights" => collect(eachrow(weights)), "biases" => biases)
              for (weights, biases) in zip(network.weights, network.biases)]
    scaling = Dict("input_mean" => network.input_mean, "input_scale" => network.input_scale,
        "output_mean" => network.output_mean, "output_scale" => network.output_scale)
    open(io -> TOML.print(io, Dict("layers" => layers, "scaling" => scaling)), file, "w")
    return file
end
