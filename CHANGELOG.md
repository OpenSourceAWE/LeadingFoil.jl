# Changelog

## Unreleased

### Added

- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of an `LEIProfile` with a confidence, from a network trained on Masure's CFD, blending into `post_stall_coefficients` past stall.
