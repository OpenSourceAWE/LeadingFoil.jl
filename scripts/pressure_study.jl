# Tests whether learning the surface pressure changes the held-out coefficients, at equal
# training time, over three seeds:
#   julia --project=scripts -t 12 scripts/pressure_study.jl [output directory]
include("train.jl")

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
    pressure_error(network, data) -> Float64

Mean absolute error of the pressure coefficients over the stations of `data`.
"""
function pressure_error(network, data)
    output = network_output(network, data.inputs)[5:end, :]
    return mean(filter(isfinite, abs.(output .- data.pressures)))
end

function study(output_dir = joinpath(@__DIR__, "..", "output", "pressure_study"))
    mkpath(output_dir)
    cases = training_cases()
    split = split_shapes(cases)
    in_set(set) = filter(c -> split[shape_key(c)] == set, cases)
    train_cases, test = in_set(:train), in_set(:test)
    log = open(joinpath(output_dir, "log.txt"), "w")
    log_lock = ReentrantLock()
    say(line) = lock(() -> (println(log, line); flush(log)), log_lock)
    data = Dict(pressure => vcat(TrainingData(train_cases; pressure),
        post_stall_data(train_cases, TrainingSettings(; pressure), StableRNG(1)))
                for pressure in (false, true))
    test_pressure = TrainingData(test; pressure = true)
    seconds = Dict(pressure => epoch_seconds(data[pressure], TrainingSettings(; pressure))
                   for pressure in (false, true, false))
    say("seconds per epoch: $seconds")
    equal_time_epochs = round(Int, 1000 * seconds[true] / seconds[false])
    arms = [(name = "coefficients only, 1000 epochs", pressure = false, weight = 0.0,
            epochs = 1000),
        (name = "coefficients only, $equal_time_epochs epochs", pressure = false,
            weight = 0.0, epochs = equal_time_epochs),
        (name = "pressure weight 1, 1000 epochs", pressure = true, weight = 1.0,
            epochs = 1000),
        (name = "pressure weight 0.3, 1000 epochs", pressure = true, weight = 0.3,
            epochs = 1000)]
    runs = [(arm, seed) for arm in arms for seed in 1:3]
    results = Vector{Any}(undef, length(runs))
    Threads.@threads :dynamic for i in eachindex(runs)
        arm, seed = runs[i]
        settings = TrainingSettings(; arm.pressure, pressure_weight = arm.weight,
            arm.epochs, seed)
        time = @elapsed network = train(data[arm.pressure], settings)
        write_network(joinpath(output_dir, "$(arm.weight)_$(arm.epochs)_seed$seed.toml"),
            network)
        pressure = arm.pressure ? pressure_error(network, test_pressure) : NaN
        results[i] = (arm = arm.name, seed, time, test = held_out_errors(network, test),
            pressure)
        say(@sprintf("%-34s seed %d  %5.0f s  test cl %.4f cd %.5f cm %.4f  cp %.4f",
            arm.name, seed, time, results[i].test.cl, results[i].test.cd,
            results[i].test.cm, pressure))
    end
    open(joinpath(output_dir, "results.csv"), "w") do io
        println(io, "arm,seed,seconds,cl,cd,log_cd,cm,convergence,cp")
        for result in results
            errors = result.test
            println(io, join((result.arm, result.seed, round(result.time), errors.cl,
                    errors.cd, errors.log_cd, errors.cm, errors.convergence,
                    result.pressure), ','))
        end
    end
    close(log)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    study(ARGS...)
end
