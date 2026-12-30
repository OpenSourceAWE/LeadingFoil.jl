using LeadingFoil, Test

const EMPTY = Ptr{Float64}(C_NULL)

"The C library's `leadingfoil_result`."
Base.@kwdef struct CResult
    cl::Ptr{Float64} = EMPTY
    cd::Ptr{Float64} = EMPTY
    cm::Ptr{Float64} = EMPTY
    confidence::Ptr{Float64} = EMPTY
    tube::Ptr{Float64} = EMPTY
    upper::Ptr{Float64} = EMPTY
    lower::Ptr{Float64} = EMPTY
end

"Compile the C library in `folder` and return the path of the shared library."
function build_library(folder)
    source = joinpath(pkgdir(LeadingFoil), "cpp")
    run(pipeline(`cmake -S $source -B $folder -DBUILD_SHARED_LIBS=ON`; stdout = devnull))
    run(pipeline(`cmake --build $folder --config Release --target leadingfoil`;
        stdout = devnull))
    return only(joinpath(root, file) for (root, _, files) in walkdir(folder)
                for file in files if endswith(file, "leadingfoil." * Base.Libc.Libdl.dlext))
end

const C_LIBRARY = build_library(mktempdir())

"The status and the arrays of `leadingfoil_evaluate`, one column per angle of attack."
function c_evaluate(profile, model_size, Re, alpha)
    n = length(alpha)
    arrays = (cl = zeros(1, n), cd = zeros(1, n), cm = zeros(1, n),
        confidence = zeros(1, n), tube = zeros(length(TUBE_ANGLES), n),
        upper = zeros(length(CANOPY_X), n), lower = zeros(length(CANOPY_X), n))
    size = findfirst(==(model_size), MODEL_SIZES) - 1
    status = GC.@preserve arrays @ccall C_LIBRARY.leadingfoil_evaluate(
        profile::Ref{LEIProfile{Float64}}, size::Cint, Re::Cdouble, n::Cint,
        alpha::Ptr{Cdouble}, CResult(; map(pointer, arrays)...)::Ref{CResult})::Cint
    return status, arrays
end

"The status, tube and canopy of `leadingfoil_shape`, one point per row."
function c_shape(profile, n)
    tube = zeros(n, 2)
    canopy = zeros(@ccall(C_LIBRARY.leadingfoil_canopy_points(n::Cint)::Cint), 2)
    status = @ccall C_LIBRARY.leadingfoil_shape(profile::Ref{LEIProfile{Float64}},
        n::Cint, view(tube, :, 1)::Ptr{Cdouble}, view(tube, :, 2)::Ptr{Cdouble},
        view(canopy, :, 1)::Ptr{Cdouble}, view(canopy, :, 2)::Ptr{Cdouble})::Cint
    return status, tube, canopy
end

@testset "C interface" begin
    profile = LEIProfile(0.1, 0.2, 0.1, -2.0, 0.2, 0.65)
    ok, invalid_argument = 0, 1

    @testset "$model_size network answers in C as in Julia" for model_size in MODEL_SIZES
        past_every_bound = (LEIProfile(0.13, 0.42, 0.17, 0.5, 0.42, 0.6),
            LEIProfile(0.025, 0.06, 0.035, -9.0, 0.08, 0.7))
        camber_past_tube_ratio = (LEIProfile(0.1, 0.2, 0.045, -2.0, 0.2, 0.65),
            LEIProfile(0.04, 0.2, 0.11, -2.0, 0.2, 0.65))
        alpha = [-400.0, -180.0, -95.0, -11.0, 0.0, 4.5, 16.0, 23.0, 180.0, 364.0]
        for shape in (profile, LEIProfile(0.05, 0.35, 0.06, -7.0, 0.35, 0.65),
                past_every_bound..., camber_past_tube_ratio...),
            Re in (8e5, 5e6, 2.2e7)
            status, result = c_evaluate(shape, model_size, Re, alpha)
            @test status == ok
            for (i, angle) in enumerate(alpha)
                expected = merge(coefficients(shape, angle, Re; model_size),
                    pressure_distribution(shape, angle, Re; model_size))
                @test all(isapprox(result[name][:, i], collect(expected[name]);
                              rtol = 1e-11, atol = 1e-12) for name in keys(result))
            end
        end
    end

    @testset "pressure stations are those of Julia" begin
        tube_angles, canopy_x = zeros(length(TUBE_ANGLES)), zeros(length(CANOPY_X))
        @ccall C_LIBRARY.leadingfoil_pressure_stations(tube_angles::Ptr{Cdouble},
            canopy_x::Ptr{Cdouble})::Cvoid
        @test tube_angles == TUBE_ANGLES
        @test canopy_x ≈ CANOPY_X
    end

    @testset "profile shape is that of Julia, whatever the camber and number of points" begin
        for t in 0.03:0.01:0.12, eta in (0.1, 0.2, 0.4),
            kappa in (0.04, 0.06, 0.09998, 0.16), n in (2, 11, 80)
            shape = LEIProfile(t, eta, kappa, -3.0, 0.25, 0.65)
            expected = profile_coordinates(shape; n)
            status, tube, canopy = c_shape(shape, n)
            @test status == ok
            @test tube ≈ expected.tube
            @test size(canopy) == size(expected.canopy) && canopy ≈ expected.canopy
        end
    end

    @testset "a result asked for alone is the one given with the others" begin
        drag = zeros(1)
        GC.@preserve drag @ccall C_LIBRARY.leadingfoil_evaluate(
            profile::Ref{LEIProfile{Float64}}, 2::Cint, 5e6::Cdouble, 1::Cint,
            [4.0]::Ptr{Cdouble}, CResult(; cd = pointer(drag))::Ref{CResult})::Cint
        @test drag == vec(last(c_evaluate(profile, :large, 5e6, [4.0])).cd)
    end

    @testset "invalid input is refused" begin
        not_finite = LEIProfile(0.1, NaN, 0.1, -2.0, 0.2, 0.65)
        for (shape, Re, alpha) in ((not_finite, 5e6, 4.0), (profile, 0.0, 4.0),
            (profile, Inf, 4.0), (profile, 5e6, NaN))
            @test first(c_evaluate(shape, :large, Re, [alpha])) == invalid_argument
        end
        @test first(c_shape(not_finite, 80)) == invalid_argument
        @test first(c_shape(profile, 1)) == invalid_argument
    end
end
