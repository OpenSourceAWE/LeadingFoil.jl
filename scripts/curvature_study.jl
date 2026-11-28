# Trains networks over curvature-penalty weights and seeds and reports, on the validation
# and test shapes, the lift's wiggle and the coefficient, pressure and post-stall errors:
#   julia --project=scripts -t 8 scripts/curvature_study.jl <output directory> <weights...>
include("train.jl")

function study(output_dir, weights; seeds = 1:2)
    mkpath(output_dir)
    cases = training_cases()
    split = split_shapes(cases)
    in_set(set) = filter(c -> split[shape_key(c)] == set, cases)
    training = in_set(:train)
    data = vcat(TrainingData(training; pressure = true),
        post_stall_data(training, TrainingSettings(), StableRNG(1)))
    curvature_points = CurvaturePoints(training)
    held_out = Dict(set => (cases = in_set(set),
                        pressure = TrainingData(in_set(set); pressure = true))
                    for set in (:validation, :test))
    log = open(joinpath(output_dir, "results.csv"), "w")
    println(log, "weight,seed,seconds,set,cl,cd,cm,cp,wiggle_005,wiggle_02,wiggle_mean,",
        "post_stall_cl_p90,post_stall_log_cd_p90,post_stall_cm_p90")
    log_lock = ReentrantLock()
    runs = [(weight, seed) for weight in weights for seed in seeds]
    Threads.@threads :dynamic for i in eachindex(runs)
        weight, seed = runs[i]
        settings = TrainingSettings(; curvature_weight = weight, seed)
        time = @elapsed network = train(data, curvature_points, settings)
        write_network(joinpath(output_dir, "weight$(weight)_seed$seed.toml"), network)
        for set in (:validation, :test)
            set_cases, set_pressure = held_out[set]
            errors = held_out_errors(network, set_cases)
            falls = lift_wiggle(network, set_cases)
            deviation = post_stall_deviation(network, set_cases, settings)
            row = join((weight, seed, round(time), set, errors.cl, errors.cd, errors.cm,
                    pressure_error(network, set_pressure), count(>(0.005), falls),
                    count(>(0.02), falls), mean(falls), deviation.cl.p90,
                    deviation.log_cd.p90, deviation.cm.p90), ',')
            lock(() -> (println(log, row); flush(log)), log_lock)
        end
    end
    close(log)
end

"""
    stall_study(output_dir)

Writes to `stall.csv` in `output_dir` how far the `cl_max` and stall angle of each network
the study saved there, and of the shipped network, lie from the CFD's on the validation and
test shapes.
"""
function stall_study(output_dir)
    cases = training_cases()
    split = split_shapes(cases)
    files = filter(f -> endswith(f, ".toml"), readdir(output_dir))
    networks = [[f => read_network(joinpath(output_dir, f)) for f in files];
                "shipped" => LeadingFoil.NETWORK]
    open(joinpath(output_dir, "stall.csv"), "w") do log
        println(log, "network,set,cl_max_median,cl_max_p90,alpha_median,alpha_p90,polars")
        for (name, network) in networks, set in (:validation, :test)
            stall = stall_difference(network,
                filter(c -> split[shape_key(c)] == set, cases))
            println(log, join((name, set, stall.cl_max..., stall.alpha..., stall.n), ','))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    study(ARGS[1], parse.(Float64, ARGS[2:end]))
end
