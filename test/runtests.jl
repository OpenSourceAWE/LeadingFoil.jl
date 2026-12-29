using LeadingFoil
using LeadingFoil: network_output, read_network, sigmoid, swish, write_network
using ForwardDiff, Preferences, Test

const PROFILE = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)

central_difference(f, x; h = 1e-5) = (f(x + h) - f(x - h)) / 2h
largest_fall(values) = maximum(accumulate(max, values) .- values)

@testset "LeadingFoil" begin
    @testset "$model_size network" for model_size in MODEL_SIZES
        network = LeadingFoil.NETWORKS[model_size]

        @testset "coefficients are smooth: derivatives match finite differences" begin
            for alpha in (-8.0, 4.0, 15.0, 21.0, 30.0)
                cl(a) = coefficients(PROFILE, a, 5e6; model_size).cl
                @test isapprox(ForwardDiff.derivative(cl, alpha),
                    central_difference(cl, alpha); rtol = 1e-5)
            end
            for kappa in (0.06, 0.11, 0.15)
                cd(k) = coefficients(LEIProfile(0.1, 0.2, k, -2.0, 0.2, 0.65), 6.0, 5e6;
                    model_size).cd
                @test isapprox(ForwardDiff.derivative(cd, kappa),
                    central_difference(cd, kappa); rtol = 1e-5)
            end
        end

        @testset "attached flow: lift rises with angle of attack, drag stays positive" begin
            polar = [coefficients(PROFILE, alpha, Re; model_size)
                     for alpha in -5:1.0:10, Re in (1e6, 2e7)]
            @test all(diff(getfield.(polar, :cl); dims = 1) .> 0)
            @test all(getfield.(polar, :cd) .> 0)
        end

        @testset "attached flow: lift never dips between CFD angles it rises across" begin
            edges = (-2.0, 0.0, 2.0, 6.0)
            falls = Float64[]
            for t in (0.04, 0.07, 0.1), eta in (0.1, 0.2, 0.35), kappa in (0.06, 0.1, 0.14),
                delta in (-6.0, -2.0, 0.0), lambda in (0.15, 0.3), Re in (1e6, 2e7)
                t / 2 <= kappa <= 2.5t || continue
                profile = LEIProfile(; t, eta, kappa, delta, lambda)
                for (left, right) in zip(edges[1:(end - 1)], edges[2:end])
                    lift = [coefficients(profile, alpha, Re; model_size).cl
                            for alpha in left:0.1:right]
                    last(lift) > first(lift) && push!(falls, largest_fall(lift))
                end
            end
            @test maximum(falls) < 0.005
        end

        @testset "confidence is high inside the data and falls outside it" begin
            @test coefficients(PROFILE, 4.0, 5e6; model_size).confidence > 0.9
            outside = ((PROFILE, 40.0, 5e6), (PROFILE, -25.0, 5e6),
                (LEIProfile(0.2, 0.2, 0.1, -2.0, 0.2, 0.65), 4.0, 5e6),
                (LEIProfile(0.1, 0.2, 0.1, -2.0, 0.2, 0.3), 4.0, 5e6),
                (LEIProfile(0.1, 0.2, 0.3, -2.0, 0.2, 0.65), 4.0, 5e6), (PROFILE, 4.0, 1e5))
            @test all(coefficients(point...; model_size).confidence < 0.01
                      for point in outside)
        end

        @testset "confidence falls gradually from the CFD's last angles of attack" begin
            for Re in (1e6, 5e6, 2e7), (edge, outward) in ((-10.0, -1.0), (22.0, 1.0))
                confidence = [coefficients(PROFILE, edge + outward * step, Re;
                                  model_size).confidence
                              for step in 0:6]
                @test confidence[3] < 0.9
                @test maximum(-diff(confidence)) < 0.4
            end
        end

        @testset "a full turn of the angle of attack changes nothing" begin
            for alpha in (-12.0, 4.0, 24.0), turn in (-360, 360)
                turned = coefficients(PROFILE, alpha + turn, 5e6; model_size)
                result = coefficients(PROFILE, alpha, 5e6; model_size)
                @test collect(turned) ≈ collect(result)
                @test pressure_distribution(PROFILE, alpha + turn, 5e6;
                    model_size).confidence ≈ turned.confidence
            end
        end

        @testset "far past stall the network follows the post-stall model" begin
            for alpha in (-150.0, -60.0, 50.0, 85.0, 120.0, 175.0), Re in (1e6, 2e7)
                result = coefficients(PROFILE, alpha, Re; model_size)
                separated = post_stall_coefficients(alpha, Re)
                @test result.cl ≈ separated.cl atol = 0.03
                @test result.cd ≈ separated.cd rtol = 0.05
                @test result.cm ≈ separated.cm atol = 0.03
            end
        end

        @testset "pressure is smooth: derivatives match finite differences" begin
            for alpha in (-4.0, 8.0, 18.0)
                load(a) = pressure_distribution(PROFILE, a, 5e6; model_size).load[12]
                @test isapprox(ForwardDiff.derivative(load, alpha),
                    central_difference(load, alpha); rtol = 1e-5)
            end
        end

        @testset "attached flow: the canopy load grows with angle of attack" begin
            for Re in (1e6, 2e7)
                total_load = [sum(pressure_distribution(PROFILE, alpha, Re;
                                  model_size).load) for alpha in -5:1.0:10]
                @test all(diff(total_load) .> 0)
            end
        end

        @testset "the stagnation point moves under the tube as angle of attack grows" begin
            stagnation(alpha) = TUBE_ANGLES[argmax(pressure_distribution(PROFILE, alpha,
                5e6; model_size).tube)]
            @test -30 <= stagnation(0.0) <= 30
            @test stagnation(12.0) < stagnation(0.0)
        end

        @testset "network survives a write and read unchanged" begin
            file = tempname()
            write_network(file, network)
            stored = read_network(file)
            @test all(getfield(stored, field) == getfield(network, field)
                      for field in fieldnames(typeof(network)))
        end

        @testset "a batch of inputs gives the columns of single evaluations" begin
            inputs = rand(size(network.weights[1], 2), 5)
            @test network_output(network, inputs) ≈
                  reduce(hcat, [network_output(network, column)
                                for column in eachcol(inputs)])
        end
    end

    @testset "activations keep finite slopes however large the pre-activation" begin
        for x in (-800.0, -40.0, 0.0, 40.0, 800.0), f in (sigmoid, swish)
            @test isfinite(ForwardDiff.derivative(f, x))
        end
    end

    @testset "post-stall model: cl and cm odd, cd even in alpha, drag peaks at 90 deg" begin
        for alpha in (10.0, 35.0, 70.0)
            positive, negative = post_stall_coefficients(alpha, 5e6),
                                 post_stall_coefficients(-alpha, 5e6)
            @test positive.cl ≈ -negative.cl
            @test positive.cm ≈ -negative.cm
            @test positive.cd ≈ negative.cd
        end
        drag = [post_stall_coefficients(alpha, 5e6).cd for alpha in 0:5.0:90]
        @test argmax(drag) == length(drag)
    end

    @testset "a profile of anything but real numbers is refused" begin
        @test_throws MethodError LEIProfile(ntuple(_ -> "0.1", 6)...)
    end

    @testset "profile shape: canopy from tube to trailing edge over (eta, kappa)" begin
        (; tube, canopy) = profile_coordinates(PROFILE)
        radius = PROFILE.t / 2
        @test all(hypot.(tube[:, 1] .- radius, tube[:, 2]) .≈ radius)
        @test minimum(tube[:, 1]) ≈ 0 atol = 1e-4
        @test hypot(canopy[1, 1] - radius, canopy[1, 2]) ≈ radius
        @test canopy[end, :] ≈ [1, 0]
        peak = argmax(canopy[:, 2])
        @test canopy[peak, 2] ≈ PROFILE.kappa atol = 1e-4
        @test canopy[peak, 1] ≈ PROFILE.eta atol = 0.01
    end

    @testset "profile shape: a more negative reflex angle lowers the trailing edge" begin
        height_at_90(delta) = (canopy = profile_coordinates(LEIProfile(0.1, 0.2, 0.1, delta,
            0.2, 0.65)).canopy; canopy[argmin(abs.(canopy[:, 1] .- 0.9)), 2])
        @test issorted([height_at_90(delta) for delta in -8.0:2.0:0.0])
    end

    @testset "profile shape: a camber below the tube's top runs the canopy straight" begin
        canopy = profile_coordinates(LEIProfile(0.12, 0.2, 0.04, 0.0, 0.2, 0.65)).canopy
        seam_x, seam_y = canopy[1, :]
        @test canopy[:, 2] ≈ seam_y .* (1 .- canopy[:, 1]) ./ (1 - seam_x)
    end

    @testset "profile shape: a camber at the tube's top runs the canopy level to eta" begin
        canopy = profile_coordinates(LEIProfile(0.12, 0.2, 0.06, -2.0, 0.2, 0.65)).canopy
        @test canopy[1, :] ≈ [0.06, 0.06]
        @test all(canopy[canopy[:, 1] .<= 0.2, 2] .≈ 0.06)
    end

    @testset "profile shape: a camber of any number of decimals has a canopy" begin
        canopy(t, kappa) =
            profile_coordinates(LEIProfile(t, 0.2, kappa, -2.0, 0.2, 0.65)).canopy
        for t in 0.03:0.03:0.12, kappa in 0.0612:0.00037:0.16
            @test canopy(t, kappa) ≈ canopy(t, round(kappa; digits = 4)) atol = 0.01 norm =
                points -> maximum(abs, points)
        end
    end

    @testset "first calls with Float64 arguments compile nothing in a fresh session" begin
        trace = tempname()
        first_calls = """using LeadingFoil
            positional = LEIProfile(0.2, 0.3, 0.1, -4.0, 0.3, 0.65)
            named = LEIProfile(t = 0.2, eta = 0.3, kappa = 0.1, delta = -4.0, lambda = 0.3)
            coefficients(positional, 8.0, 1e6)
            pressure_distribution(named, 8.0, 1e6)"""
        # bare binary: the test runner's flags select a cache built with coverage on
        run(`$(Base.julia_cmd()[1]) --project=$(Base.active_project()) --startup-file=no
            --trace-compile=$trace -e $first_calls`)
        compiled = isfile(trace) ? read(trace, String) : ""
        @test !occursin("LeadingFoil", compiled) skip = !load_preference(LeadingFoil,
            "precompile_workload", true)
    end

    include("c_interface.jl")
    include("plotting.jl")
end
