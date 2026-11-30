# LeadingFoil.jl

Fast, smooth aerodynamic model of leading-edge-inflatable kite profiles, trained on Kasper Masure's CFD data.

```julia
using LeadingFoil
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
coefficients(profile, 6.0, 5e6)    # (cl = …, cd = …, cm = …, confidence = …)
```

See the documentation for the trained ranges.

## Training data

The network is trained on the RANS CFD dataset of Masure's MSc thesis, which also built the Extra-Trees regression that LeadingFoil is compared against; the same work is published as Poland et al. Please cite both when you use LeadingFoil:

- Masure, K. R. G.: *Regression Model of Leading Edge Inflatable Kite Profile Aerodynamics*. MSc thesis, TU Delft, 2025. https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9
- Poland, J. A. W., Masure, K. R. G., Cayon, O., Schmehl, R.: Computational aerodynamics for soft-wing kite design. *Wind Energy Science* 11(11), 4147-4178, 2026. https://doi.org/10.5194/wes-11-4147-2026

The training code is in `scripts/`. It needs the CFD data, which is not public.
