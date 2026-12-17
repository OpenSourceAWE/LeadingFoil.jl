# Renders the documentation's figures that need Masure's CFD data, the README's among them,
# into docs/src/assets:
#   julia --project=scripts -t auto scripts/docs_figures.jl queries
#   python scripts/extra_trees.py output/docs output/docs/query.csv
#   julia --project=scripts -t auto scripts/docs_figures.jl
include("pressure_check.jl")
include("compare.jl")

RUN_DIR = joinpath(@__DIR__, "..", "output", "docs")
ASSETS = joinpath(@__DIR__, "..", "docs", "src", "assets")

"""
    write_run(run_dir)

The held-out split of every CFD case and the committed weights, in `run_dir` as `train.jl`
writes them, with the query points of the Extra-Trees comparison.
"""
function write_run(run_dir)
    mkpath(run_dir)
    cases = training_cases()
    write_cases(joinpath(run_dir, "cases.csv"), cases, split_shapes(cases))
    cp(LeadingFoil.weights_file(LeadingFoil.DEFAULT_MODEL_SIZE),
        joinpath(run_dir, "network.toml"); force = true)
    queries(run_dir)
end

"""
    training_reference(label, data)

The coefficients of the samples of `data` as a reference of `plot_polars`.
"""
training_reference(label, data::TrainingData) = (; label,
    alpha = atand.(data.inputs[6, :], data.inputs[7, :]), cl = data.targets[1, :],
    cd = exp.(data.targets[2, :]), cm = data.targets[3, :])

"""
    plot_training_points(file, cases; settings=TrainingSettings(), draws=6)

One training polar of `cases` over the whole circle: its CFD cases, and the post-stall and
interpolated points of `draws` independent draws, against the network.
"""
function plot_training_points(file, cases; settings = TrainingSettings(), draws = 6)
    split = split_shapes(cases)
    shape = minimum(key for key in keys(split)
                    if split[key] == :train && key[1:3] == (0.1, 0.2, 0.1))
    polar = filter(c -> shape_key(c) == shape && c.Re == 5e6, cases)
    rng = StableRNG(settings.seed)
    post_stall = reduce(vcat, [post_stall_data(polar, settings, rng) for _ in 1:draws])
    interpolated = reduce(vcat, [interpolated_data(polar, settings, rng) for _ in 1:draws])
    references = [training_reference("CFD", TrainingData(filter(converged, polar))),
        training_reference("interpolated", interpolated),
        training_reference("post-stall model", post_stall)]
    figure = plot_polars(profile(first(polar)), 5e6; references, labels = ["LeadingFoil"],
        title = "what the network is trained on, for one profile")
    save(file, figure; px_per_unit = 1.5)
end

"""
    shape_distance(family, profile)

How far a family's `(t, eta, delta, lambda)` lies from those of `profile`, each scaled by
its trained span.
"""
shape_distance(family, profile) =
    sum(abs.(family .- (profile.t, profile.eta, profile.delta, profile.lambda)) ./
        (0.1, 0.3, 8.0, 0.3))

"""
    held_out_cambers(cases, split; near) -> Vector{LEIProfile}

The lowest, a middle and the highest camber of the held-out shapes that differ in camber
alone, from the family whose cambers span widest, the one nearest the profile `near`
among equals.
"""
function held_out_cambers(cases, split;
        near = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2))
    families = Dict{NTuple{4, Float64}, Vector{Float64}}()
    for ((t, eta, kappa, delta, lambda), set) in split
        set == :test && push!(get!(families, (t, eta, delta, lambda), Float64[]), kappa)
    end
    filter!(family -> length(family[2]) >= 3, families)
    family = argmax(collect(keys(families))) do key
        (maximum(families[key]) - minimum(families[key]), -shape_distance(key, near))
    end
    kappas = sort(families[family])
    return [LEIProfile(family[1], family[2], kappa, family[3], family[4], first(cases).phi)
            for kappa in kappas[[1, cld(length(kappas), 2), end]]]
end

"""
    plot_lead(file, cases; Re=5e6)

The README's and the home page's figure, and the docs' link preview at the size preview
cards use: three held-out shapes beside their lift and drag over the CFD's angles of
attack, with their converged CFD as markers.
"""
function plot_lead(file, cases; Re = 5e6)
    shapes = held_out_cambers(cases, split_shapes(cases))
    references = map(enumerate(shapes)) do (i, shape)
        polar = filter(case -> profile(case) == shape && case.Re == Re && converged(case),
            cases)
        (; training_reference("CFD, held out of training", TrainingData(polar))...,
            color = Makie.wong_colors()[i], marker = :circle)
    end
    labels = ["camber $(round(Int, 100 * shape.kappa)) %" for shape in shapes]
    theme = Theme(fontsize = 30, Lines = (linewidth = 3.5,), Scatter = (markersize = 15,))
    figure = with_theme(theme) do
        plot_polars(shapes, Re; alpha = -10:0.1:22, labels, references,
            quantities = (:cl, :cd), shapes = true, size = (1200, 627),
            title = "A neural network that reproduces the CFD of kite profiles")
    end
    save(file, figure; px_per_unit = 2)
end

"""
    evaluation_microseconds(network; rounds=200, calls=1000)

The time of one `coefficients` call with `network` [µs]: the fastest mean over `rounds`
rounds of `calls` calls.
"""
function evaluation_microseconds(network; rounds = 200, calls = 1000)
    shape = LEIProfile(t = 0.07, eta = 0.2, kappa = 0.1, delta = -2.0, lambda = 0.3)
    coefficients(shape, 5.0, 1e6; network)
    fastest = minimum(1:rounds) do _
        @elapsed(foreach(_ -> coefficients(shape, 5.0, 1e6; network), 1:calls)) / calls
    end
    return 1e6 * fastest
end

"""
    size_errors(run_dir, cases) -> Vector{NamedTuple}

For each of `MODEL_SIZES`, the errors of `held_out_errors` on the test shapes of `cases`
of every seed trained in `run_dir/sizes/<size>/s<seed>/network.toml`, and the time of one
evaluation of the shipped weights.
"""
function size_errors(run_dir, cases)
    split = split_shapes(cases)
    test = TrainingData(filter(case -> split[shape_key(case)] == :test, cases);
        pressure = true)
    return map(LeadingFoil.MODEL_SIZES) do name
        seeds = readdir(joinpath(run_dir, "sizes", String(name)); join = true)
        errors = [held_out_errors(read_network(joinpath(seed, "network.toml")), test)
                  for seed in seeds]
        (; name, errors,
            microseconds = evaluation_microseconds(LeadingFoil.NETWORKS[name]))
    end
end

"""
    render(run_dir=RUN_DIR, assets=ASSETS)

Every figure of the documentation that needs the CFD data, the README's among them, as PNG
files in `assets`.
"""
function render(run_dir = RUN_DIR, assets = ASSETS)
    mkpath(assets)
    cases = training_cases()
    plot_lead(joinpath(assets, "preview.png"), cases)
    network = read_network(joinpath(run_dir, "network.toml"))
    overall = only(filter(e -> e.Re === nothing && e.band == "all", errors_beside_trees(
        read_csv(joinpath(run_dir, "extra_trees_test.csv")), network)))
    plot_accuracy(joinpath(assets, "accuracy.png"), size_errors(run_dir, cases),
        overall.trees)
    trees = read_csv(joinpath(run_dir, "extra_trees_query.csv"))
    polar, _ = sweeps(run_dir)
    plot_polar(joinpath(assets, "held_out_polar.png"), polar, trees[1:length(polar)],
        read_csv(joinpath(run_dir, "cases.csv")), network)
    check(joinpath(run_dir, "network.toml"), joinpath(assets, "held_out_pressure.png"))
    plot_training_points(joinpath(assets, "training_points.png"), cases)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) ? render() : write_run(RUN_DIR)
end
