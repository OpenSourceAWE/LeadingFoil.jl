# Changelog

## Unreleased

### Changed

- The first `coefficients` and `pressure_distribution` call with `Float64` arguments in a session takes well under a millisecond instead of about 0.35 s of compilation: both are compiled when the package is precompiled, which takes about a second longer.
- Everything in the package, the trained weights in `data/network.toml` included, is licensed LGPL-3.0-only instead of MIT, copyright Bart van de Lint. The profile generator ported from Vortex-Step-Method is under both, keeping its MIT notice.
- `scripts/train.jl` takes its gradients by automatic differentiation of a loss written on the package's own forward pass (Zygote through DifferentiationInterface.jl, AdamW from Optimisers.jl) instead of hand-written backpropagation. It trains the same network, step for step; the shipped weights are unchanged.

### Added

- The documentation is published at https://OpenSourceAWE.github.io/LeadingFoil.jl: `dev` from every push to `main`, `stable` from each release tag. The README links it and shows a profile with its polar over the whole circle and a held-out polar against the CFD and Extra-Trees.
- Plotting, in a package extension loaded with MakieControlPlots and a Makie backend; LeadingFoil itself does not depend on Makie. `plot_profiles` draws profile shapes, `plot_shape_parameters` what each shape parameter does over its trained range, `plot_polars` lift, drag, moment and confidence of several profiles or Reynolds numbers over the whole circle with the trained angles shaded and reference data as markers, and `plot_pressure` the pressure on tube and canopy beside the profile.
- `profile_coordinates(profile)`: the tube and canopy of an `LEIProfile`, by Masure's profile generator.
- Documentation drawn by these plots: what LeadingFoil is and how accurate it is against the CFD and Masure's Extra-Trees, pages on the profile shape, polars and pressure, and a page on the method: encoding, network, training data, post-stall and interpolated points, accuracy and limits.
- `CITATION.cff`, and full citations of the training data's sources, Masure's MSc thesis (TU Delft, 2025), Poland et al. (Wind Energy Science, 2026) and the Zenodo deposit of the CFD dataset, in the README, docs and scripts.
- `pressure_distribution(profile, alpha, Re)`: pressure coefficients on the tube and on both canopy faces at fixed stations, and the load across the canopy, from the same network.
- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of an `LEIProfile` with a confidence, from one network trained on Masure's CFD and, past it, on `post_stall_coefficients` joined to each profile's CFD, smooth from -180° to 180°, and between the CFD's angles of attack on a shape-preserving interpolation of each polar, so lift does not dip where the CFD's rises.
