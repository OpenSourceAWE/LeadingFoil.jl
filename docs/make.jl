using Documenter, DocumenterMermaid, LeadingFoil
using CairoMakie, MakieControlPlots

makedocs(; sitename = "LeadingFoil.jl", checkdocs = :exports,
    modules = [LeadingFoil, Base.get_extension(LeadingFoil, :LeadingFoilMakieExt)],
    remotes = nothing,
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://OpenSourceAWE.github.io/LeadingFoil.jl/stable",
        description = "A neural network that reproduces the CFD of leading-edge-" *
                      "inflatable kite profiles: lift, drag, moment and pressure in " *
                      "microseconds.",
        repolink = "https://github.com/OpenSourceAWE/LeadingFoil.jl"),
    pages = ["Home" => "index.md", "Profile shape" => "shape.md", "Polars" => "polars.md",
        "Pressure distribution" => "pressure.md", "C interface" => "c_interface.md",
        "Method" => "method.md", "Reference" => "reference.md"])

deploydocs(; repo = "github.com/OpenSourceAWE/LeadingFoil.jl", devbranch = "main")
