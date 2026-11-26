using LinearAlgebra, Statistics

"""
    MasureCase

One converged-or-not CFD case of Masure's LEI profile study: its Reynolds number,
the profile parameters of its configuration string, and the coefficients and
convergence measures `CFD_profile_results.dat` holds for it.
"""
struct MasureCase
    "Reynolds number [-]"
    Re::Float64
    "tube diameter / chord [-]"
    t::Float64
    "chordwise position of maximum camber / chord [-]"
    eta::Float64
    "height of maximum camber / chord [-]"
    kappa::Float64
    "trailing-edge reflex angle [deg]"
    delta::Float64
    "camber tension [-]"
    lambda::Float64
    "leading-edge tension [-]"
    phi::Float64
    "angle of attack [deg]"
    alpha::Float64
    cl::Float64
    cd::Float64
    cm::Float64
    "final residuals of the lift, drag and moment coefficients [-]"
    cl_res::Float64
    cd_res::Float64
    cm_res::Float64
    "solver iterations run"
    iterations::Int
    "largest y+ on the wall [-]"
    yplus_max::Float64
    "folder of its results table, holding its `OF_Cp` and `OF_Cf` surface files"
    folder::String
    "name of its surface files: Reynolds number and configuration string"
    name::String
end

"""
    parse_config(config) -> NamedTuple

The profile parameters and angle of attack of a configuration string such as
`t0.1_cx0.08_cy0.06_r0_LE0.65_camTE0.1_a12`, under the names this package uses.
"""
function parse_config(config::AbstractString)
    fields = Dict{String, Float64}()
    for field in split(config, '_')
        key = match(r"^[A-Za-z]+", field).match
        fields[key] = parse(Float64, field[(length(key) + 1):end])
    end
    return (t = fields["t"], eta = fields["cx"], kappa = fields["cy"], delta = fields["r"],
        lambda = fields["camTE"], phi = fields["LE"], alpha = fields["a"])
end

"""
    read_results(file) -> Vector{MasureCase}

Every row of one `CFD_profile_results.dat`, ignoring the NUL padding some rows start with.
"""
function read_results(file::AbstractString)
    cases = MasureCase[]
    for line in eachline(file)
        startswith(line, '#') && continue
        columns = split(replace(line, '\0' => ""))
        isempty(columns) && continue
        number(i) = parse(Float64, columns[i])
        shape = parse_config(columns[2])
        push!(cases, MasureCase(number(1), shape.t, shape.eta, shape.kappa, shape.delta,
            shape.lambda, shape.phi, shape.alpha, number(5), number(3), number(7),
            number(21), number(22), number(23), parse(Int, columns[24]), number(25),
            dirname(file), "Re$(columns[1])_$(columns[2])"))
    end
    return cases
end

"""
    read_masure(root="/home/agent/data/masure_cfd") -> Vector{MasureCase}

Every case of every Reynolds number and tube diameter under `root`.
"""
function read_masure(root::AbstractString = "/home/agent/data/masure_cfd")
    cases = MasureCase[]
    for re_folder in sort(readdir(root; join = true)),
        folder in readdir(re_folder; join = true)
        startswith(basename(folder), "OF_Results") || continue
        append!(cases, read_results(joinpath(folder, "CFD_profile_results.dat")))
    end
    return cases
end

"""
    SurfaceStations

Where the pressure and skin-friction distributions are sampled: angles around the tube
[deg], zero at the leading edge and positive over its top, and chordwise positions on each
face of the canopy [-].
"""
struct SurfaceStations
    tube_angles::Vector{Float64}
    canopy_x::Vector{Float64}
end

"""
    station_count(stations)

Number of stations, each sampled once for the pressure and once for the skin friction.
"""
station_count(stations::SurfaceStations) =
    length(stations.tube_angles) + 2 * length(stations.canopy_x)

"""
    read_surface(file) -> Matrix

The `x`, `y` and value columns of one `OF_Cp` or `OF_Cf` file, one row per point.
"""
read_surface(file::AbstractString) =
    reduce(vcat, [parse.(Float64, split(line))' for line in eachline(file)
                  if !startswith(line, '#') && !isempty(strip(line))])

"""
    on_tube(x, y, t)

Whether the point lies on the tube, a circle of diameter `t` touching the leading edge at
the origin.
"""
on_tube(x, y, t) = abs(hypot(x - t / 2, y) - t / 2) < 0.02t

tube_angle(x, y, t) = atand(y, t / 2 - x)

"""
    canopy_offsets(x, y; neighbours=20)

Signed distance of each canopy point from a quadratic through its nearest `neighbours`,
in their principal axes: positive on the upper face, left of the direction from leading
to trailing edge.
"""
function canopy_offsets(x, y; neighbours = 20)
    points = [x y]
    return map(eachrow(points)) do point
        near = partialsortperm(vec(sum(abs2, points .- point'; dims = 2)),
            1:min(neighbours, length(x)))
        centred = points[near, :] .- mean(points[near, :]; dims = 1)
        tangent = eigvecs(Symmetric(centred' * centred))[:, 2]
        tangent[1] + 2tangent[2] < 0 && (tangent = -tangent)
        along = centred * tangent
        across = centred * [-tangent[2], tangent[1]]
        fit = [ones(length(near)) along along .^ 2] \ across
        return across[1] - evalpoly(along[1], fit)
    end
end

"""
    interpolate_stations(coordinate, value, stations)

`value` interpolated linearly in `coordinate` at each station, `NaN` outside the points.
"""
function interpolate_stations(coordinate, value, stations)
    order = sortperm(coordinate)
    coordinate, value = coordinate[order], value[order]
    return map(stations) do station
        (isempty(coordinate) || !(coordinate[1] <= station <= coordinate[end])) &&
            return NaN
        i = clamp(searchsortedlast(coordinate, station), 1, length(coordinate) - 1)
        weight = (station - coordinate[i]) / (coordinate[i + 1] - coordinate[i])
        return isfinite(weight) ? value[i] + weight * (value[i + 1] - value[i]) : value[i]
    end
end

"""
    surface_values(points, t, upper, stations)

One surface file's values at the tube, upper-canopy and lower-canopy stations, in that
order; `upper` says which points off the tube lie on the upper face.
"""
function surface_values(points, t, upper, stations::SurfaceStations)
    x, y, value = eachcol(points)
    tube = on_tube.(x, y, t)
    lower = .!tube .& .!upper
    return [interpolate_stations(tube_angle.(x[tube], y[tube], t), value[tube],
                stations.tube_angles)
            interpolate_stations(x[upper], value[upper], stations.canopy_x)
            interpolate_stations(x[lower], value[lower], stations.canopy_x)]
end

"""
    surface_targets(case, stations) -> Vector

The pressure and then the skin-friction coefficients of `case` at `stations`, all `NaN`
where the CFD wrote no surface files for it.
"""
function surface_targets(case::MasureCase, stations::SurfaceStations)
    files = [joinpath(case.folder, "OF_$kind", "$(lowercase(kind))_$(case.name).dat")
             for kind in ("Cp", "Cf")]
    all(isfile, files) || return fill(NaN, 2 * station_count(stations))
    pressure, friction = read_surface.(files)
    points = vcat(pressure, friction)
    canopy = .!on_tube.(points[:, 1], points[:, 2], case.t)
    upper = falses(size(points, 1))
    upper[canopy] = canopy_offsets(points[canopy, 1], points[canopy, 2]) .> 0
    in_pressure = 1:size(pressure, 1)
    in_friction = (size(pressure, 1) + 1):size(points, 1)
    return [surface_values(pressure, case.t, upper[in_pressure], stations)
            surface_values(friction, case.t, upper[in_friction], stations)]
end
