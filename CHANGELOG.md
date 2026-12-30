# Changelog

## Unreleased

### Added

- A C interface in `cpp/`: a C++20 library without dependencies that gives the coefficients, the pressure distribution and the profile's shape, with the three trained networks compiled in. CMake builds it, also from another project.
- `model_size` keyword on `coefficients`, `pressure_distribution` and `plot_pressure`, choosing among three trained networks in `MODEL_SIZES`: `:small` (4 × 32, about half the time of v0.1.0's network, lift error 0.0176), `:medium` (6 × 64, 1.5 times the time, 0.0105) and `:large` (4 × 128, the default).

### Changed

- New default weights, four hidden layers of 128 instead of 64, so every output changes. On the held-out shapes the mean absolute error falls from 0.0116 to 0.0099 in lift, 0.0015 to 0.00135 in drag and 0.0019 to 0.0016 in moment, and one evaluation takes 2.3 times as long. `confidence` now falls gradually from the CFD's last angle of attack, about 0.55 at 2° past it, instead of staying at one for 2° and then dropping in a step. Lift no longer dips between CFD angles across which the CFD's rises, from each of the four training seeds tried for every size. `data/network.toml` is now `data/network_large.toml`.

### Fixed

- `profile_coordinates` of a camber height `kappa` with more than four decimals: it threw "no seam angle" for some, and for others let the canopy leave the tube tens of degrees too far back. Shapes with up to four decimals are unchanged.
- `profile_coordinates` at a camber of exactly the tube's radius, `kappa == t/2`: the canopy leaves the tube at its top and runs level to `eta`, as in Masure's generator and the CFD's meshes. It was up to 0.0005 chord too low.
- `confidence` ignores full turns of `alpha`, as the coefficients do: 364° gives that of 4° instead of zero.
- `plot_profiles`, `plot_polars` and `plot_pressure` draw more than seven curves instead of throwing a `BoundsError`; the colours then repeat.
- The legend of `plot_polars` names the references also where `:confidence` is the first of `quantities`.
- `LEIProfile` of arguments that are not real numbers throws a `MethodError` instead of overflowing the stack.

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
