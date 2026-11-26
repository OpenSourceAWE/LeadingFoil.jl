# LeadingFoil.jl

Lift, drag and pitching moment coefficients of leading-edge-inflatable (LEI) kite profiles from a small neural network trained on Kasper Masure's RANS CFD of about 135 000 profile, angle-of-attack and Reynolds-number combinations. It follows NeuralFoil's design: a network evaluated in plain Julia from committed weights, a confidence output that falls off outside the training data, and a separated-flow model joined on past the trained angles of attack. Every output is smooth and differentiable in every input.

```julia
using LeadingFoil
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
(; cl, cd, cm, confidence) = coefficients(profile, 6.0, 5e6)
```

The shape parameters carry the names of VortexStepMethod.jl's geometry YAML: tube diameter `t`, chordwise position `eta` and height `kappa` of maximum camber, trailing-edge reflex angle `delta` in degrees, camber tension `lambda` and leading-edge tension `phi`, all but `delta` relative to the chord.

## Trained range

| input | range |
|---|---|
| `t` | 0.03 to 0.12 |
| `eta` | 0.08 to 0.4 |
| `kappa` | 0.04 to 0.16, and between `t/2` and `2.5t` |
| `delta` | -8° to 0° |
| `lambda` | 0.1 to 0.4 |
| `phi` | 0.65 |
| `alpha` | -10° to 22° |
| `Re` | 1e6 to 2e7 |

Outside these ranges `confidence` decays towards zero. Past the trained angles of attack (-10° to 22°) the network is held at the nearest trained angle and never extrapolated. The coefficients there are [`post_stall_coefficients`](@ref) plus their difference from the network at that angle, fading as cos²α, so they start where the network ends and equal the post-stall model from 90° on.
