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
            number(21), number(22), number(23), parse(Int, columns[24]), number(25)))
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
