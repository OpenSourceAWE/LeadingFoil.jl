# Changelog

## Unreleased

The first release.

### Added

- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of a leading-edge-inflatable kite profile, an `LEIProfile`, with a confidence that the result lies inside what the network learned. One small network trained on Masure's RANS CFD gives them, smooth and differentiable in every input from -180° to 180°: past the CFD it follows `post_stall_coefficients`, a separated-flow model joined to each profile's CFD.
- `pressure_distribution(profile, alpha, Re)`: pressure coefficients on the tube (`TUBE_ANGLES`) and both canopy faces (`CANOPY_X`), and the load across the canopy, from the same network.
- `profile_coordinates(profile)`: the tube and canopy of a profile, by Masure's profile generator.
- The trained weights in `data/network.toml`, evaluated in plain Julia: the package depends on TOML and PrecompileTools alone, and its first `Float64` call in a session takes well under a millisecond.
- Plotting, in a package extension loaded with MakieControlPlots and a Makie backend: `plot_profiles`, `plot_shape_parameters`, `plot_polars` and `plot_pressure`.
- Documentation at https://OpenSourceAWE.github.io/LeadingFoil.jl: accuracy against the CFD and Masure's Extra-Trees, the profile shape, polars, pressure, and the method.
- `CITATION.cff`, citing the training data's sources: Masure's MSc thesis (TU Delft, 2025), Poland et al. (Wind Energy Science, 2026) and the Zenodo deposit of the CFD dataset.
- Licensed LGPL-3.0-only, the weights included; the profile generator ported from Vortex-Step-Method keeps its MIT notice as well.
- The documentation is published at https://OpenSourceAWE.github.io/LeadingFoil.jl: `dev` from every push to `main`, `stable` from each release tag. The README and the home page open on three held-out profiles beside their lift and drag over the CFD's angles of attack, against the CFD, in one figure that is also every docs page's link preview: pasting a docs link into LinkedIn, Slack and the like shows it at 1200×627 with a one-line description; the README also shows a held-out polar against the CFD and Extra-Trees. The polar over the whole circle is on the method page, beside how the network is trained where there is no CFD and how its confidence falls there.
- Plotting, in a package extension loaded with MakieControlPlots and a Makie backend; LeadingFoil itself does not depend on Makie. `plot_profiles` draws profile shapes, `plot_shape_parameters` what each shape parameter does over its trained range, `plot_polars` lift, drag, moment and confidence, or any of them, of several profiles or Reynolds numbers over any range of angles of attack, the trained angles shaded where the range leaves them, with the profiles' shapes beside them on request and reference data as markers, and `plot_pressure` the pressure on tube and canopy beside the profile.
- `profile_coordinates(profile)`: the tube and canopy of an `LEIProfile`, by Masure's profile generator.
- Documentation drawn by these plots: what LeadingFoil is and how accurate it is against the CFD and Masure's Extra-Trees, pages on the profile shape, polars and pressure, and a page on the method: encoding, network, training data, post-stall and interpolated points, accuracy and limits.
- `CITATION.cff`, and full citations of the training data's sources, Masure's MSc thesis (TU Delft, 2025), Poland et al. (Wind Energy Science, 2026) and the Zenodo deposit of the CFD dataset, in the README, docs and scripts.
- `pressure_distribution(profile, alpha, Re)`: pressure coefficients on the tube and on both canopy faces at fixed stations, and the load across the canopy, from the same network.
- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of an `LEIProfile` with a confidence, from one network trained on Masure's CFD and, past it, on `post_stall_coefficients` joined to each profile's CFD, smooth from -180° to 180°, and between the CFD's angles of attack on a shape-preserving interpolation of each polar, so lift does not dip where the CFD's rises.
