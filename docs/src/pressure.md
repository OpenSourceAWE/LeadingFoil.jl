# Pressure distribution

For coupling with a structural model, [`pressure_distribution`](@ref) gives the pressure coefficient along the surface instead of only the section totals: on the tube at the angles [`TUBE_ANGLES`](@ref), on the upper and lower canopy faces at the chordwise positions [`CANOPY_X`](@ref), and the load across the single-skin canopy, lower face minus upper face. [`plot_pressure`](@ref) draws them beside the profile's shape:

```@example pressure
using CairoMakie, LeadingFoil
import MakieControlPlots
CairoMakie.activate!(type = "png")
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
(; tube, upper, lower, load, confidence) = pressure_distribution(profile, 6.0, 5e6)
plot_pressure(profile, [0.0, 6.0, 14.0], 5e6)
```

Tube angles run from the leading edge, positive over the top of the tube and negative under it, continuing past -180° round its rear to where the lower canopy face joins it. Which stations lie on the surface depends on the shape: where the canopy leaves the tube is the structural model's geometry, and a station beyond the end of a surface holds the value at that end.

On a profile held out of training, the network's pressure follows the CFD's on the tube and on both canopy faces, before and after stall:

![Pressure on a held-out shape: LeadingFoil and the CFD at 6° and 16°](assets/held_out_pressure.png)

The same network gives the coefficients and the pressure. Integrated on the profile's shape, the pressure gives back the lift and moment `coefficients` returns: on held-out CFD shapes within 0.007 in lift and 0.0016 in moment for half the cases, and within 0.021 and 0.004 for nine in ten. The pressure is learned from the CFD alone, so past its angles of attack it is not trained and only `coefficients` holds. Skin friction is not returned; it carries most of the drag but little of the lift and moment.
