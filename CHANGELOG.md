# Changelog

## Unreleased

### Added

- `CITATION.cff`, and full citations of the training data's sources, Masure's MSc thesis (TU Delft, 2025) and Poland et al. (Wind Energy Science, 2026), in the README, docs and scripts.
- `pressure_distribution(profile, alpha, Re)`: pressure coefficients on the tube and on both canopy faces at fixed stations, and the load across the canopy, from the same network.
- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of an `LEIProfile` with a confidence, from one network trained on Masure's CFD and, past it, on `post_stall_coefficients` joined to each profile's CFD, smooth from -180° to 180°.
