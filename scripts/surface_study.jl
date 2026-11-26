# Tests whether learning the surface pressure and skin friction improves the held-out
# coefficients, at equal training time, over three seeds:
#   julia --project=scripts -t 12 scripts/surface_study.jl [output directory]
include("train.jl")

const STATION_LAYOUTS = (
    coarse = SurfaceStations(collect(range(-150, 150, 8)), collect(range(0.1, 0.95, 8))),
    fine = SurfaceStations(collect(range(-165, 165, 16)),
        0.08 .+ 0.9 .* (1 .- cospi.(range(0, 1, 16))) ./ 2)
)

"""
    epoch_seconds(data, settings; epochs=10) -> Float64

Wall time of one training epoch on `data`, from a run of `epochs` after a warm-up.
"""
function epoch_seconds(data, settings; epochs = 10)
    train(data, TrainingSettings(settings; epochs = 1))
    return @elapsed(train(data, TrainingSettings(settings; epochs))) / epochs
end

TrainingSettings(settings::TrainingSettings; changes...) = TrainingSettings(;
    (name => getfield(settings, name) for name in fieldnames(TrainingSettings))...,
    changes...)

"""
    surface_error(network, data) -> Float64

Mean absolute error of the surface outputs on normalised `data`, in standard deviations.
"""
function surface_error(network, data)
    output = normalised_output(network, data.inputs)[5:end, :]
    errors = abs.(output .- data.surfaces)
    return mean(filter(isfinite, errors))
end

function study(output_dir = joinpath(@__DIR__, "..", "output", "surface_study"))
    mkpath(output_dir)
    cases = training_cases()
    split = split_shapes(cases)
    in_set(set) = filter(c -> split[shape_key(c)] == set, cases)
    train_cases, validation, test = in_set(:train), in_set(:validation), in_set(:test)
    log = open(joinpath(output_dir, "log.txt"), "w")
    log_lock = ReentrantLock()
    say(line) = lock(() -> (println(log, line); flush(log)), log_lock)
    shipped = held_out_errors(LeadingFoil.NETWORK, test)
    say(@sprintf("shipped network, test: cl %.4f cd %.5f cm %.4f", shipped.cl, shipped.cd,
        shipped.cm))
    data = Dict{Symbol, TrainingData}(:none => TrainingData(train_cases))
    held_out = Dict{Symbol, TrainingData}()
    for (layout, stations) in pairs(STATION_LAYOUTS)
        data[layout] = TrainingData(train_cases, stations)
        held_out[layout] = TrainingData(validation, stations)
        coverage = vec(mean(isfinite, data[layout].surfaces[:, data[layout].converged];
            dims = 2))
        say("$layout coverage per station: " * join(round.(coverage; digits = 2), " "))
    end
    settings(layout) = TrainingSettings(stations = layout == :none ? nothing :
                                                   STATION_LAYOUTS[layout])
    seconds = Dict(layout => epoch_seconds(data[layout], settings(layout))
                   for layout in (:none, :coarse, :fine, :none))
    say("seconds per epoch: $seconds")
    equal_time_epochs = round(Int, 1000 * seconds[:fine] / seconds[:none])
    arms = [(name = "coefficients only, 1000 epochs", layout = :none, epochs = 1000),
        (name = "coefficients only, $equal_time_epochs epochs", layout = :none,
            epochs = equal_time_epochs),
        (name = "coarse stations, 1000 epochs", layout = :coarse, epochs = 1000),
        (name = "fine stations, 1000 epochs", layout = :fine, epochs = 1000)]
    runs = [(arm, seed) for arm in arms for seed in 1:3]
    results = Vector{Any}(undef, length(runs))
    Threads.@threads :dynamic for i in eachindex(runs)
        arm, seed = runs[i]
        run_settings = TrainingSettings(settings(arm.layout); epochs = arm.epochs, seed)
        time = @elapsed network = train(data[arm.layout], run_settings)
        coefficients_only = coefficient_network(network)
        write_network(joinpath(output_dir, "$(arm.layout)_$(arm.epochs)_seed$seed.toml"),
            coefficients_only)
        surface = arm.layout == :none ? NaN :
                  surface_error(network, normalised(held_out[arm.layout], network))
        results[i] = (arm = arm.name, seed, time,
            test = held_out_errors(coefficients_only, test),
            validation = held_out_errors(coefficients_only, validation), surface)
        say(@sprintf("%-34s seed %d  %5.0f s  test cl %.4f cd %.5f cm %.4f  surface %.3f",
            arm.name, seed, time, results[i].test.cl, results[i].test.cd,
            results[i].test.cm, surface))
    end
    open(joinpath(output_dir, "results.csv"), "w") do io
        println(io, "arm,seed,seconds,set,cl,cd,log_cd,cm,convergence,surface")
        for result in results, set in (:test, :validation)
            errors = getfield(result, set)
            println(io, join((result.arm, result.seed, round(result.time), set, errors.cl,
                    errors.cd, errors.log_cd, errors.cm, errors.convergence,
                    result.surface), ','))
        end
    end
    close(log)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    study(ARGS...)
end
