# Renders the documentation's figures that need Masure's CFD data, and the README's, into
# docs/src/assets:
#   julia --project=scripts -t auto scripts/docs_figures.jl queries
#   python scripts/extra_trees.py output/docs output/docs/query.csv
#   julia --project=scripts -t auto scripts/docs_figures.jl
include("pressure_check.jl")
include("compare.jl")

const RUN_DIR = joinpath(@__DIR__, "..", "output", "docs")
const ASSETS = joinpath(@__DIR__, "..", "docs", "src", "assets")

"""
    write_run(run_dir)

The held-out split of every CFD case and the committed weights, in `run_dir` as `train.jl`
writes them, with the query points of the Extra-Trees comparison.
"""
function write_run(run_dir)
    mkpath(run_dir)
    cases = training_cases()
    write_cases(joinpath(run_dir, "cases.csv"), cases, split_shapes(cases))
    cp(LeadingFoil.WEIGHTS_FILE, joinpath(run_dir, "network.toml"); force = true)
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
    render_readme(assets=ASSETS)

The README's profile and its polar over the whole circle at three Reynolds numbers, as
PNG files in `assets`.
"""
function render_readme(assets = ASSETS)
    profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
    save(joinpath(assets, "readme_profile.png"), plot_profiles(profile); px_per_unit = 1.5)
    save(joinpath(assets, "readme_polar.png"), plot_polars(profile, [1e6, 5e6, 2e7]);
        px_per_unit = 1.5)
end

"""
    render(run_dir=RUN_DIR, assets=ASSETS)

Every figure of the documentation that needs the CFD data, and the README's, as PNG files
in `assets`.
"""
function render(run_dir = RUN_DIR, assets = ASSETS)
    mkpath(assets)
    render_readme(assets)
    network = read_network(joinpath(run_dir, "network.toml"))
    errors = held_out_errors(read_csv(joinpath(run_dir, "extra_trees_test.csv")), network)
    plot_accuracy(joinpath(assets, "accuracy.png"), errors)
    trees = read_csv(joinpath(run_dir, "extra_trees_query.csv"))
    polar, _ = sweeps(run_dir)
    plot_polar(joinpath(assets, "held_out_polar.png"), polar, trees[1:length(polar)],
        read_csv(joinpath(run_dir, "cases.csv")), network)
    check(joinpath(run_dir, "network.toml"), joinpath(assets, "held_out_pressure.png"))
    plot_training_points(joinpath(assets, "training_points.png"), training_cases())
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) ? render() : write_run(RUN_DIR)
end
