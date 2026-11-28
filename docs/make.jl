using Documenter, LeadingFoil

makedocs(; sitename = "LeadingFoil.jl", modules = [LeadingFoil], checkdocs = :exports,
    remotes = nothing, pages = ["Home" => "index.md", "Reference" => "reference.md"])
