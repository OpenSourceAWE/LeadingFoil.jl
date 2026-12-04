using Documenter, DocumenterMermaid, LeadingFoil
using CairoMakie
import MakieControlPlots

makedocs(; sitename = "LeadingFoil.jl", modules = [LeadingFoil], checkdocs = :exports,
    remotes = nothing,
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://OpenSourceAWE.github.io/LeadingFoil.jl/stable",
        repolink = "https://github.com/OpenSourceAWE/LeadingFoil.jl"),
    pages = ["Home" => "index.md", "Profile shape" => "shape.md", "Polars" => "polars.md",
        "Pressure distribution" => "pressure.md", "Method" => "method.md",
        "Reference" => "reference.md"])

deploydocs(; repo = "github.com/OpenSourceAWE/LeadingFoil.jl", devbranch = "main")
