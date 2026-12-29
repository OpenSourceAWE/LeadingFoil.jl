# LeadingFoil.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://OpenSourceAWE.github.io/LeadingFoil.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://OpenSourceAWE.github.io/LeadingFoil.jl/dev)
[![CI](https://github.com/OpenSourceAWE/LeadingFoil.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/OpenSourceAWE/LeadingFoil.jl/actions/workflows/CI.yml?query=branch%3Amain)

![Three kite profiles held out of training beside their lift and drag from -10° to 22°: the network's curves pass through the CFD's points](https://raw.githubusercontent.com/OpenSourceAWE/LeadingFoil.jl/main/docs/src/assets/preview.png)

Fast, smooth aerodynamic model of leading-edge-inflatable kite profiles: a small neural network trained on Kasper Masure's RANS CFD. Above, three profiles it never saw in training, at a Reynolds number of 5e6: its lift and drag, the lines, against the CFD, the points, through stall.

On a profile held out of training, the network follows the CFD through stall, where Masure's Extra-Trees regression smooths over the drop in lift:

![The polar of a held-out profile: LeadingFoil, the CFD and Extra-Trees](https://raw.githubusercontent.com/OpenSourceAWE/LeadingFoil.jl/main/docs/src/assets/held_out_polar.png)

## Installation

LeadingFoil needs [Julia](https://julialang.org/downloads/) 1.12 or later. In the Julia REPL:

```julia
using Pkg
Pkg.add("LeadingFoil")
Pkg.add(["MakieControlPlots", "CairoMakie"])   # only for the plots
```

## Usage

```julia
using LeadingFoil
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
coefficients(profile, 6.0, 5e6)            # (cl = …, cd = …, cm = …, confidence = …)
pressure_distribution(profile, 6.0, 5e6)   # (tube = …, upper = …, lower = …, load = …, confidence = …)
```

With MakieControlPlots and a Makie backend loaded, LeadingFoil's plotting extension draws profiles, polars and pressure distributions:

```julia
using CairoMakie, MakieControlPlots
plot_polars(profile, [1e6, 5e6, 2e7]; alpha = -10:0.25:22)
```

The [documentation](https://OpenSourceAWE.github.io/LeadingFoil.jl/stable) shows the accuracy against the CFD, the polar over the whole circle, and the trained ranges and method behind this outline.

From C, C++ or any language that calls C, the library in [`cpp/`](cpp) gives the same results without Julia. CMake builds it with the trained networks inside, and the [C interface page](https://OpenSourceAWE.github.io/LeadingFoil.jl/dev/c_interface/) shows how to use it from another project.

## The model

A fully connected network with 9 inputs, hidden layers of swish units and 89 linear outputs, trained in three sizes. The `model_size` keyword chooses one, as in NeuralFoil, trading speed for accuracy:

| `model_size` | hidden layers | weights | held-out lift error | one evaluation |
|---|---|---|---|---|
| `:small` | 4 × 32 | 6 425 | 0.0176 | 2.1 µs |
| `:medium` | 6 × 64 | 27 225 | 0.0105 | 6.0 µs |
| `:large` (default) | 4 × 128 | 62 297 | 0.0099 | 9.5 µs |

```julia
coefficients(profile, 5.0, 1e6; model_size = :small)
```

The trained weights are in [`data/`](data), and [`src/network.jl`](src/network.jl) evaluates them in plain Julia. As in NeuralFoil, no machine-learning framework is used at run time: the package depends on TOML alone.

## Inputs and outputs

- **In** ([`src/profile.jl`](src/profile.jl)): the profile's shape parameters `t`, `eta`, `kappa`, `delta` and `lambda`; the angle of attack as `sin α`, `cos α` and `sin 2α`, so the network is periodic over the whole circle; and `log Re`. Each input is normalised by the training data's mean and spread.
- **Out** ([`src/coefficients.jl`](src/coefficients.jl), [`src/pressure.jl`](src/pressure.jl)): lift `cl`, drag `cd` (learned as `log cd`, so it stays positive) and quarter-chord moment `cm`; a `confidence`; and the pressure coefficient at 37 stations round the tube and 24 on each canopy face.
- **Confidence** is the network's estimate that a converged CFD case exists at this point, times a penalty that decays outside the trained ranges.

## Training data

- Masure's RANS CFD: 135 083 cases, three Reynolds numbers (1e6, 5e6, 2e7) and angles of attack from -10° to 22°. The shapes span `t` 0.03–0.12, `eta` 0.08–0.4, `kappa` 0.04–0.16, `delta` -8°–0° and `lambda` 0.1–0.4, at `phi` 0.65.
- **Past the CFD's angles**: points from Truong's separated-flow model ([`src/post_stall.jl`](src/post_stall.jl)), joined to each polar's last converged CFD values, so one network covers -180° to 180°.
- **Between the CFD's angles**: points on a shape-preserving interpolation of each polar, so the lift does not dip between two angles across which the CFD's rises.
- [`scripts/train.jl`](scripts/train.jl) trains the network in plain Julia. It uses a Huber loss on the coefficients and the pressure, a cross-entropy loss on whether each CFD case converged, and AdamW. Whole shapes, with all their angles and Reynolds numbers, are split three ways: 75 % for training, 10 % for validation and 15 % for testing. The validation shapes choose the training epoch, the seed and the sizes; the test shapes are scored once, at the end.
- On the test shapes the default network's mean absolute error is 0.0099 in lift, 0.00135 in drag and 0.0016 in moment. For Masure's Extra-Trees regression, trained on the same shapes, it is 0.0285, 0.0041 and 0.0042 ([`scripts/compare.jl`](scripts/compare.jl)).

## Limits

- Confidence drops outside the trained ranges, at any `phi` other than 0.65, and near 18°–22°, where the CFD often did not converge.
- Past -10° and 22° the coefficients come from the separated-flow model, not from CFD, and confidence falls from one at the CFD's last angle to close to zero 5° past it.
- The pressure is learned from the CFD alone, so it is not trained past the CFD's angles. Skin friction is not returned.

## Citing the training data

The network is trained on the RANS CFD dataset of Masure's MSc thesis. The same thesis built the Extra-Trees regression that LeadingFoil is compared against, and the work is published as Poland et al. Please cite all three when you use LeadingFoil:

- Masure, K. R. G.: *Regression Model of Leading Edge Inflatable Kite Profile Aerodynamics*. MSc thesis, TU Delft, 2025. https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9
- Poland, J. A. W., Masure, K. R. G., Cayon, O., Schmehl, R.: Computational aerodynamics for soft-wing kite design. *Wind Energy Science* 11(11), 4147-4178, 2026. https://doi.org/10.5194/wes-11-4147-2026
- Masure, K. R. G.: RANS CFD dataset of leading-edge-inflatable kite profiles. Zenodo. https://doi.org/10.5281/zenodo.16925833

The dataset will be available from this Zenodo deposit, so anyone can retrain the network with the scripts in [`scripts/`](scripts/).

## Licence

LGPL-3.0-only, copyright Bart van de Lint, the trained weights included. The profile generator in [`src/shape.jl`](src/shape.jl) is ported from [Vortex-Step-Method](https://github.com/awegroup/Vortex-Step-Method) and also stays under its MIT licence, copyright Oriol Cayon, Jelle Poland and TU Delft.
