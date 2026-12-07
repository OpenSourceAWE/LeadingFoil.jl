# Changelog

## LeadingFoil v0.1.0 2026-12-07

The first release.

### Added

- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of a leading-edge-inflatable kite profile, an `LEIProfile`, with a confidence that the result lies inside what the network learned. One small network trained on Masure's RANS CFD gives them, smooth and differentiable in every input from -180° to 180°: past the CFD it follows `post_stall_coefficients`, a separated-flow model joined to each profile's CFD.
- `pressure_distribution(profile, alpha, Re)`: pressure coefficients on the tube (`TUBE_ANGLES`) and both canopy faces (`CANOPY_X`), and the load across the canopy, from the same network.
- `profile_coordinates(profile)`: the tube and canopy of a profile, by Masure's profile generator.
- The trained weights in `data/network.toml`, evaluated in plain Julia: the package depends on TOML and PrecompileTools alone, and its first `Float64` call in a session takes well under a millisecond.
- Plotting, in a package extension loaded with MakieControlPlots and a Makie backend: `plot_profiles`, `plot_shape_parameters` and `plot_pressure`, and a method of MakieControlPlots' `plot_polars` for `LEIProfile`s, so `using LeadingFoil, MakieControlPlots` leaves both packages' `plot_polars` usable.
- Documentation at https://OpenSourceAWE.github.io/LeadingFoil.jl, opening on held-out profiles against the CFD: accuracy against the CFD and Masure's Extra-Trees, the profile shape, polars, pressure, and the method.
- `CITATION.cff`, citing the training data's sources: Masure's MSc thesis (TU Delft, 2025), Poland et al. (Wind Energy Science, 2026) and the Zenodo deposit of the CFD dataset.
- Runs on Julia 1.12 and later, as MakieControlPlots 0.1.28 does.
- Licensed LGPL-3.0-only, the weights included; the profile generator ported from Vortex-Step-Method keeps its MIT notice as well.
