# LeadingFoil.jl

Fast, smooth aerodynamic model of leading-edge-inflatable kite profiles, trained on Masure's CFD data.

```julia
using LeadingFoil
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
coefficients(profile, 6.0, 5e6)    # (cl = …, cd = …, cm = …, confidence = …)
```

The network's training code is in `scripts/`; it needs the CFD data, which is not public. See the documentation for the trained ranges.
