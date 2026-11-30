# Changelog

## Unreleased

### Changed

- Code and docs are licensed AGPL-3.0-or-later instead of MIT, copyright Bart van de Lint. The trained weights are his, all rights reserved, and not to be published without the agreement of the owners of the CFD data they are trained on.

### Added

- `CITATION.cff`, and full citations of the training data's sources, Masure's MSc thesis (TU Delft, 2025) and Poland et al. (Wind Energy Science, 2026), in the README, docs and scripts.
- `pressure_distribution(profile, alpha, Re)`: pressure coefficients on the tube and on both canopy faces at fixed stations, and the load across the canopy, from the same network.
- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of an `LEIProfile` with a confidence, from one network trained on Masure's CFD and, past it, on `post_stall_coefficients` joined to each profile's CFD, smooth from -180° to 180°, and between the CFD's angles of attack on a shape-preserving interpolation of each polar, so lift does not dip where the CFD's rises.
