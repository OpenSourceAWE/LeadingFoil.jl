# Changelog

## Unreleased

### Added

- `coefficients(profile, alpha, Re)`: lift, drag and moment coefficients of an `LEIProfile` with a confidence, from a network trained on Masure's CFD, joined to `post_stall_coefficients` past the trained angles of attack.
