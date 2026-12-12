# Reads Masure's CFD cases, the data every script here trains on or compares with.
# The data and the Extra-Trees regression come from Masure, K. R. G.: Regression Model
#   of Leading Edge Inflatable Kite Profile Aerodynamics. MSc thesis, TU Delft, 2025.
#   https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9
# published as Poland, J. A. W., Masure, K. R. G., Cayon, O., Schmehl, R.: Computational
#   aerodynamics for soft-wing kite design. Wind Energy Science 11(11), 4147-4178, 2026.
#   https://doi.org/10.5194/wes-11-4147-2026
# The CFD data is deposited on Zenodo: https://doi.org/10.5281/zenodo.16925833
using LeadingFoil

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
    read_surface(file) -> Matrix

The `x`, `y` and value columns of one `OF_Cp` or `OF_Cf` file, one row per point, in the
order the points follow the profile's contour.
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

"""
    unwrapped_tube_angles(x, y, t)

Angles [deg] around the tube of points that follow its contour, zero at the leading edge
and positive over its top, continuing past -180 round its rear.
"""
function unwrapped_tube_angles(x, y, t)
    angles = atand.(y, t / 2 .- x)
    for i in 2:length(angles)
        angles[i] -= 360 * round((angles[i] - angles[i - 1]) / 360)
    end
    return angles .- 360 * round(angles[argmin(x)] / 360)
end

"""
    longest_cyclic_run(mask) -> Vector{Int}

Indices of the longest run of `true` in `mask`, read as a ring.
"""
function longest_cyclic_run(mask::AbstractVector{Bool})
    n = length(mask)
    start = findfirst(!, mask)
    start === nothing && return collect(1:n)
    best_end, best_length, run_length = start, 0, 0
    for k in 1:n
        i = mod1(start + k, n)
        run_length = mask[i] ? run_length + 1 : 0
        run_length > best_length && ((best_end, best_length) = (i, run_length))
    end
    return [mod1(best_end - k, n) for k in (best_length - 1):-1:0]
end

"""
    surface_parts(points, t) -> (tube, upper, lower)

Indices of the contour-ordered `points` on the tube and on the upper and lower canopy
faces, the faces each from the tube to the trailing edge.
"""
function surface_parts(points::AbstractMatrix, t)
    x, y = points[:, 1], points[:, 2]
    tube = longest_cyclic_run(on_tube.(x, y, t))
    canopy = [mod1(tube[end] + k, length(x)) for k in 1:(length(x) - length(tube))]
    trailing_edge = argmax(x[canopy])
    leaving, returning = canopy[1:trailing_edge], reverse(canopy[trailing_edge:end])
    angles = unwrapped_tube_angles(x[tube], y[tube], t)
    return angles[end] > angles[1] ? (tube, leaving, returning) :
           (tube, returning, leaving)
end

"""
    interpolate_stations(coordinate, value, stations)

`value` interpolated linearly in `coordinate` at each station and held at the end values
beyond the points; `NaN` without points.
"""
function interpolate_stations(coordinate, value, stations)
    isempty(coordinate) && return fill(NaN, length(stations))
    order = sortperm(coordinate)
    coordinate, value = coordinate[order], value[order]
    return map(stations) do station
        station <= coordinate[1] && return value[1]
        station >= coordinate[end] && return value[end]
        i = searchsortedlast(coordinate, station)
        weight = (station - coordinate[i]) / (coordinate[i + 1] - coordinate[i])
        return isfinite(weight) ? value[i] + weight * (value[i + 1] - value[i]) : value[i]
    end
end

"""
    pressure_file(case) -> String

The `OF_Cp` surface file of `case`, which the CFD did not write for every case.
"""
pressure_file(case::MasureCase) = joinpath(case.folder, "OF_Cp", "cp_$(case.name).dat")

"""
    pressure_targets(case) -> Vector

The pressure coefficients of `case` at `LeadingFoil.TUBE_ANGLES` and at
`LeadingFoil.CANOPY_X` on the upper and then the lower canopy face, all `NaN` where the
CFD wrote no pressure file for it.
"""
function pressure_targets(case::MasureCase)
    file = pressure_file(case)
    isfile(file) || return fill(NaN, LeadingFoil.PRESSURE_OUTPUTS)
    points = read_surface(file)
    x, y, cp = eachcol(points)
    tube, upper, lower = surface_parts(points, case.t)
    return [interpolate_stations(unwrapped_tube_angles(x[tube], y[tube], case.t), cp[tube],
                LeadingFoil.TUBE_ANGLES)
            interpolate_stations(x[upper], cp[upper], LeadingFoil.CANOPY_X)
            interpolate_stations(x[lower], cp[lower], LeadingFoil.CANOPY_X)]
end
