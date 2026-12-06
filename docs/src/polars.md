# Polars

[`coefficients`](@ref) gives the lift, drag and quarter-chord pitching moment coefficients, nose up positive, of a profile at an angle of attack in degrees and a Reynolds number, with a `confidence` between 0 and 1. [`plot_polars`](@ref) draws them over any range of angles of attack, the trained angles shaded where the range leaves them:

```@example polars
using CairoMakie, LeadingFoil
import MakieControlPlots
CairoMakie.activate!(type = "png")
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
plot_polars(profile, [1e6, 5e6, 2e7]; alpha = -20:0.25:40)
```

Several profiles at one Reynolds number are compared the same way; the labels name what differs between them:

```@example polars
cambers = [LEIProfile(; t = 0.1, eta = 0.2, kappa, delta = -2, lambda = 0.2)
           for kappa in (0.06, 0.1, 0.14)]
plot_polars(cambers, 5e6; alpha = -20:0.25:40)
```

Measurements or other models are drawn as markers beside the network's curves, as `references`; here the separated-flow model the network follows far past stall, [`post_stall_coefficients`](@ref):

```@example polars
angles = -180:15.0:180
separated = post_stall_coefficients.(angles, 5e6)
plot_polars(profile, 5e6; references = [(label = "post-stall model", alpha = angles,
    cl = getfield.(separated, :cl), cd = getfield.(separated, :cd),
    cm = getfield.(separated, :cm))])
```

Over the trained angles alone, a subset of the coefficients is drawn beside the profiles' shapes, as on the [home page](index.md), with no shading:

```@example polars
plot_polars(cambers, 5e6; alpha = -10:0.25:22, quantities = (:cl, :cd), shapes = true)
```
