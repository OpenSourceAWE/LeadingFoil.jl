using Documenter, DocumenterMermaid, LeadingFoil
using CairoMakie
import MakieControlPlots

makedocs(; sitename = "LeadingFoil.jl", modules = [LeadingFoil], checkdocs = :exports,
    remotes = nothing,
    pages = ["Home" => "index.md", "Profile shape" => "shape.md", "Polars" => "polars.md",
        "Pressure distribution" => "pressure.md", "Method" => "method.md",
        "Reference" => "reference.md"])
