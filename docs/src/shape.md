# Profile shape

[`LEIProfile`](@ref) holds the six shape parameters of the profile generator of Masure's MSc thesis, under the names of VortexStepMethod.jl's geometry YAML: tube diameter `t`, chordwise position `eta` and height `kappa` of maximum camber, trailing-edge reflex angle `delta` in degrees, camber tension `lambda` and leading-edge tension `phi`, all but `delta` relative to the chord. [`profile_coordinates`](@ref) builds the shape they describe, as the CFD meshed it: the tube circle and the canopy from where it leaves the tube to the trailing edge.

```@example shape
using CairoMakie, LeadingFoil, MakieControlPlots
CairoMakie.activate!(type = "png")
(; tube, canopy) = profile_coordinates(LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1,
    delta = -2, lambda = 0.2))
size(canopy)
```

Each parameter varied over its trained range, the others held:

```@example shape
plot_shape_parameters()
```

The tube diameter sets the size of the leading edge, and the camber position and height move the canopy's highest point. A negative reflex angle bends the trailing edge down. The camber tension fills out the canopy behind its highest point, and the leading-edge tension the curve from the tube up to it. Where the camber height is exactly at the tube's top, the canopy leaves the tube there and runs level to the highest point. Where it is below, the canopy runs straight from the tube to the trailing edge.

Profiles compare on one axis with [`plot_profiles`](@ref):

```@example shape
plot_profiles([LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2),
    LEIProfile(t = 0.06, eta = 0.3, kappa = 0.12, delta = -6, lambda = 0.3)];
    labels = ["thick tube, forward camber", "thin tube, aft camber"])
```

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

Outside these ranges `confidence` decays towards zero.
