"""
    Network{T}

Fully connected network with swish activations between its layers and a linear output.
"""
struct Network{T <: AbstractFloat}
    "weight matrix of each layer, outputs × inputs"
    weights::Vector{Matrix{T}}
    "bias vector of each layer"
    biases::Vector{Vector{T}}
end

"""
    swish(x)

`x * sigmoid(x)`, the activation between layers.
"""
swish(x) = x / (1 + exp(-x))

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
    network_output(network, input)

The network's output for `input`, a vector or a matrix with one column per sample.
"""
function network_output(network::Network, input::AbstractVecOrMat)
    for i in eachindex(network.weights)
        input = activation(network, i, affine(network, i, input))
    end
    return input
end

"""
    read_network(file) -> Network{Float64}

The network stored in the TOML `file` by [`write_network`](@ref).
"""
function read_network(file::AbstractString)
    layers = TOML.parsefile(file)["layers"]
    weights = [permutedims(reduce(hcat, Vector{Float64}.(layer["weights"])))
               for layer in layers]
    biases = [Vector{Float64}(layer["biases"]) for layer in layers]
    return Network(weights, biases)
end

"""
    write_network(file, network)

Store `network` as TOML, one table per layer with its weights row by row.
"""
function write_network(file::AbstractString, network::Network)
    layers = [Dict("weights" => collect(eachrow(weights)), "biases" => biases)
              for (weights, biases) in zip(network.weights, network.biases)]
    open(io -> TOML.print(io, Dict("layers" => layers)), file, "w")
    return file
end
