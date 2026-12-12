# LeadingFoil.jl

![Three kite profiles held out of training beside their lift and drag from -10° to 22°: the network's curves pass through the CFD's points](assets/preview.png)

Three kite profiles the network never saw in training, at a Reynolds number of 5e6: its lift and drag, the lines, against the CFD, the points, through stall.

LeadingFoil gives the lift, drag and pitching moment of a leading-edge-inflatable (LEI) kite profile, and the pressure on its tube and canopy, at any angle of attack from -180° to 180°. A small neural network, evaluated in plain Julia from committed weights, learned them from the RANS CFD of about 135 000 profile, angle-of-attack and Reynolds-number combinations. One call takes about ten microseconds, and every output is smooth and differentiable in every input, so it fits inside a kite simulation or an optimiser.

## Installation

LeadingFoil needs [Julia](https://julialang.org/downloads/) 1.12 or later. In the Julia REPL:

```julia
using Pkg
Pkg.add("LeadingFoil")
Pkg.add(["MakieControlPlots", "CairoMakie"])   # only for the plots
```

## A first profile

An LEI profile is an inflated tube at the leading edge with a single-skin canopy stretched behind it. Six parameters describe its shape:

```@example home
using CairoMakie, LeadingFoil, MakieControlPlots
CairoMakie.activate!(type = "png")
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
plot_profiles(profile)
```

Its coefficients come from one call, with a `confidence` that the result lies inside what the network learned:

```@example home
(; cl, cd, cm, confidence) = coefficients(profile, 6.0, 5e6)
map(value -> round(value; digits = 4), (; cl, cd, cm, confidence))
```

Over the CFD's angles of attack, -10° to 22°, the network is trained on CFD; past them it follows a separated-flow model, as [the method](method.md#Where-there-is-no-CFD) shows:

```@example home
plot_polars(profile, 5e6; alpha = -10:0.25:22)
```

## How good it is

On 518 profile shapes held out of training, 18 804 converged CFD cases, the default network's mean absolute error is 0.0099 in lift, 0.00135 in drag and 0.0016 in moment coefficient: 2.1 to 5.2 times smaller than that of Masure's Extra-Trees regression refitted on the same training shapes, in every coefficient, at every Reynolds number and in stall. Smaller networks, chosen with `model_size`, trade accuracy for speed:

![Mean absolute error on the held-out CFD shapes and time per evaluation, for each network size and for Extra-Trees](assets/accuracy.png)

On one of those held-out shapes, the network follows the CFD through stall, where the trees smooth over the drop in lift, and carries on past the CFD's angles, where the trees stay flat:

![The polar of a held-out shape: LeadingFoil, the CFD and Extra-Trees](assets/held_out_polar.png)

[The method](method.md) says how the network is built and trained, and where it should not be trusted.

## Training data

The network is trained on the RANS CFD dataset of Masure's MSc thesis, which also built the Extra-Trees regression that LeadingFoil is compared against; the same work is published as Poland et al. Please cite all three when you use LeadingFoil:

- Masure, K. R. G.: *Regression Model of Leading Edge Inflatable Kite Profile Aerodynamics*. MSc thesis, TU Delft, 2025. <https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9>
- Poland, J. A. W., Masure, K. R. G., Cayon, O., Schmehl, R.: Computational aerodynamics for soft-wing kite design. *Wind Energy Science* 11(11), 4147-4178, 2026. <https://doi.org/10.5194/wes-11-4147-2026>
- Masure, K. R. G.: RANS CFD dataset of leading-edge-inflatable kite profiles. Zenodo. <https://doi.org/10.5281/zenodo.16925833>

The dataset will be available from this Zenodo deposit, so anyone can retrain the network with the scripts in `scripts/`.

## Plotting

The plots on these pages come from LeadingFoil's Makie extension, which loads once `MakieControlPlots` and a Makie backend are loaded beside LeadingFoil; LeadingFoil itself does not depend on Makie. Load MakieControlPlots with `using`: [`plot_polars`](@ref) is MakieControlPlots' own function, which LeadingFoil adds a method to for its profiles. Makie and MakieControlPlots both export `save` and `plot`, so call those qualified, as `Makie.save`, where both are loaded. Every plotting function returns a Makie `Figure`.
