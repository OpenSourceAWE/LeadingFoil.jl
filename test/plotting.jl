using CairoMakie
using MakieControlPlots
CairoMakie.activate!()

"""
    line_data(axis)

The points of every line drawn in `axis`, in drawing order.
"""
line_data(axis) = [plot[1][] for plot in axis.scene.plots if plot isa Lines]

axes_of(figure) = [block for block in figure.content if block isa Axis]

@testset "plots" begin
    @testset "loaded together, LeadingFoil and MakieControlPlots clash in no name" begin
        user = Module()
        Core.eval(user, :(using LeadingFoil, MakieControlPlots))
        @test all(name -> isdefined(user, name), names(LeadingFoil))
        @test Core.eval(user, :(plot_polars($PROFILE, 5e6; alpha = -10:2.0:22))) isa Figure
        @test Core.eval(user, :(plot_polars((alpha = [0.0, 4.0], cl = [0.1, 0.5])))) isa
              MakieControlPlots.PlotX
    end

    @testset "polars draw the coefficients of every profile and Reynolds number" begin
        profiles = [PROFILE, LEIProfile(0.1, 0.2, 0.14, -2.0, 0.2, 0.65)]
        figure = plot_polars(profiles, 5e6; alpha = -180:10.0:180)
        axes = axes_of(figure)
        @test length(axes) == 4
        cl_lines = line_data(axes[1])
        @test length(cl_lines) == 2
        @test last.(cl_lines[2]) ≈ [coefficients(profiles[2], alpha, 5e6).cl
                                    for alpha in -180:10.0:180]
        band = only(plot for plot in axes[1].scene.plots if plot isa VSpan)
        @test (band[1][][1], band[2][][1]) == (-10.0, 22.0)
        labels = [entry.label[] for entry in figure.content[end].entrygroups[][1][2]]
        @test labels == ["trained α", "κ=0.1", "κ=0.14"]
    end

    @testset "polars at several Reynolds numbers of one profile are labelled by Re" begin
        figure = plot_polars(PROFILE, [1e6, 2e7]; alpha = -20:5.0:30,
            references = [(label = "data", alpha = [0.0, 10.0], cl = [0.5, 1.2],
                cd = [0.02, 0.05], cm = [-0.1, -0.1])])
        labels = [entry.label[] for entry in figure.content[end].entrygroups[][1][2]]
        @test labels == ["trained α", "Re=1e6", "Re=2e7", "data"]
    end

    @testset "polars over the trained angles: chosen panels, shapes beside, no shading" begin
        profiles = [PROFILE, LEIProfile(0.1, 0.2, 0.14, -2.0, 0.2, 0.65)]
        figure = plot_polars(profiles, 5e6; alpha = -10:2.0:22, quantities = (:cl, :cd),
            shapes = true)
        shape_axis, cl_axis, cd_axis = axes_of(figure)
        @test length(line_data(shape_axis)) == 4
        @test last.(line_data(cd_axis)[2]) ≈ [coefficients(profiles[2], alpha, 5e6).cd
                                              for alpha in -10:2.0:22]
        @test !any(plot isa VSpan for plot in cl_axis.scene.plots)
    end

    @testset "references sharing a label share one legend entry" begin
        references = [(label = "CFD", color = colour, marker = :circle, alpha = [0.0],
                          cl = [0.5], cd = [0.02], cm = [-0.1]) for colour in (:red, :blue)]
        figure = plot_polars(PROFILE, [1e6, 2e7]; alpha = -10:2.0:22, references,
            quantities = (:cl,))
        labels = [entry.label[] for entry in figure.content[end].entrygroups[][1][2]]
        @test labels == ["Re=1e6", "Re=2e7", "CFD"]
    end

    @testset "profiles draw the shape the geometry gives" begin
        axis = axes_of(plot_profiles(PROFILE))[1]
        canopy = profile_coordinates(PROFILE).canopy
        @test first.(line_data(axis)[2]) ≈ canopy[:, 1]
        @test last.(line_data(axis)[2]) ≈ canopy[:, 2]
    end

    @testset "shape parameters: three shapes in each of six panels" begin
        axes = axes_of(plot_shape_parameters())
        @test length(axes) == 6
        @test all(length(line_data(axis)) == 6 for axis in axes)
    end

    @testset "pressure draws the tube, both faces and the load at each angle" begin
        model_size = first(MODEL_SIZES)
        figure = plot_pressure(PROFILE, [4.0, 12.0], 5e6; model_size)
        tube_axis, canopy_axis, load_axis = axes_of(figure)
        pressure = pressure_distribution(PROFILE, 12.0, 5e6; model_size)
        @test last.(line_data(tube_axis)[2]) ≈ pressure.tube
        @test last.(line_data(canopy_axis)[4]) ≈ pressure.lower
        @test last.(line_data(load_axis)[2]) ≈ pressure.load
    end
end
