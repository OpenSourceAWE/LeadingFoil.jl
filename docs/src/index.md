# LeadingFoil.jl

Lift, drag and pitching moment coefficients of leading-edge-inflatable (LEI) kite profiles from a small neural network trained on the RANS CFD of about 135 000 profile, angle-of-attack and Reynolds-number combinations from Kasper Masure's MSc thesis and the paper publishing the same work:

- Masure, K. R. G.: *Regression Model of Leading Edge Inflatable Kite Profile Aerodynamics*. MSc thesis, TU Delft, 2025. <https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9>
- Poland, J. A. W., Masure, K. R. G., Cayon, O., Schmehl, R.: Computational aerodynamics for soft-wing kite design. *Wind Energy Science* 11(11), 4147-4178, 2026. <https://doi.org/10.5194/wes-11-4147-2026>
- Masure, K. R. G.: RANS CFD dataset of leading-edge-inflatable kite profiles. Zenodo. <https://doi.org/10.5281/zenodo.16925833>

The dataset will be available from this Zenodo deposit, so anyone can retrain the network with the scripts in `scripts/`.

It follows NeuralFoil's design: a network evaluated in plain Julia from committed weights, a confidence output that falls off outside the training data, and a separated-flow model it learned past the CFD's angles of attack, so one network covers the whole circle from -180° to 180°. Every output is smooth and differentiable in every input.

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

Outside these ranges `confidence` decays towards zero. Past the CFD's angles of attack the network was trained on [`post_stall_coefficients`](@ref), joined to each profile's last converged CFD values, and follows it closely far past stall. Between the CFD's angles of attack, which lie 2° to 5° apart in attached flow, it was also trained on a shape-preserving interpolation of each profile's polar, so its lift does not dip between two angles across which the CFD's lift rises.

## Pressure distribution

For coupling with a structural model, [`pressure_distribution`](@ref) gives the pressure coefficient along the surface instead of only the section totals: on the tube at the angles [`TUBE_ANGLES`](@ref), on the upper and lower canopy faces at the chordwise positions [`CANOPY_X`](@ref), and the load across the single-skin canopy, lower face minus upper face.

```julia
(; tube, upper, lower, load, confidence) = pressure_distribution(profile, 6.0, 5e6)
```

Tube angles run from the leading edge, positive over the top of the tube and negative under it, continuing past -180° round its rear to where the lower canopy face joins it. Which stations lie on the surface depends on the shape: where the canopy leaves the tube is the structural model's geometry, and a station beyond the end of a surface holds the value at that end. The same network gives the coefficients and the pressure. Integrated on the profile's shape, the pressure gives back the lift and moment `coefficients` returns: on held-out CFD shapes within 0.007 in lift and 0.0016 in moment for half the cases, and within 0.021 and 0.004 for nine in ten. The pressure is learned from the CFD alone, so past its angles of attack it is not trained and only `coefficients` holds. Skin friction is not returned; it carries most of the drag but little of the lift and moment.
