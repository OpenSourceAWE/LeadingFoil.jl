# Trains networks over the weights of the points interpolated between CFD angles and over
# seeds, and reports for them and for the shipped network, on the validation and test
# shapes, the lift's wiggle and the coefficient, pressure, post-stall and stall errors:
#   julia --project=scripts -t 8 scripts/interpolation_study.jl <output dir> <weights...>
include("train.jl")

"""
    held_out_rows(name, seed, seconds, network, held_out, settings) -> Vector{String}

CSV rows of the errors of `network` on each held-out set of `held_out`, a dictionary of
the set's cases and pressure data by set name.
"""
function held_out_rows(name, seed, seconds, network, held_out, settings)
    return map(collect(held_out)) do (set, (cases, pressure))
        errors = held_out_errors(network, cases)
        falls = lift_wiggle(network, cases)
        deviation = post_stall_deviation(network, cases, settings)
        stall = stall_difference(network, cases)
        join((name, seed, round(seconds), set, errors.cl, errors.cd, errors.cm,
                held_out_errors(network, pressure).cp, count(>(0.005), falls),
                count(>(0.02), falls), mean(falls), deviation.cl.p90,
                deviation.log_cd.p90, deviation.cm.p90, stall.cl_max..., stall.alpha...),
            ',')
    end
end

function study(output_dir, weights; seeds = 1:2)
    mkpath(output_dir)
    cases = training_cases()
    split = split_shapes(cases)
    in_set(set) = filter(c -> split[shape_key(c)] == set, cases)
    training = in_set(:train)
    held_out = Dict(set => (cases = in_set(set),
                        pressure = TrainingData(in_set(set); pressure = true))
                    for set in (:validation, :test))
    log = open(joinpath(output_dir, "results.csv"), "w")
    println(log, "weight,seed,seconds,set,cl,cd,cm,cp,wiggle_005,wiggle_02,wiggle_mean,",
        "post_stall_cl_p90,post_stall_log_cd_p90,post_stall_cm_p90,cl_max_median,",
        "cl_max_p90,stall_alpha_median,stall_alpha_p90")
    shipped = LeadingFoil.NETWORKS[LeadingFoil.DEFAULT_MODEL_SIZE]
    println.(log, held_out_rows("shipped", 0, 0.0, shipped, held_out, TrainingSettings()))
    log_lock = ReentrantLock()
    runs = [(weight, seed) for weight in weights for seed in seeds]
    Threads.@threads :dynamic for i in eachindex(runs)
        weight, seed = runs[i]
        settings = TrainingSettings(; interpolation_weight = weight, seed)
        seconds = @elapsed network = train(training_data(training, settings), settings)
        write_network(joinpath(output_dir, "weight$(weight)_seed$seed.toml"), network)
        rows = held_out_rows(weight, seed, seconds, network, held_out, settings)
        lock(() -> (println.(log, rows); flush(log)), log_lock)
    end
    close(log)
end

if abspath(PROGRAM_FILE) == @__FILE__
    study(ARGS[1], parse.(Float64, ARGS[2:end]))
end
