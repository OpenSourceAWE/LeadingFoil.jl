# Method

LeadingFoil follows the design of NeuralFoil: a small fully connected network, evaluated in plain Julia from weights committed to the repository, with no machine-learning framework at run time.

## Network

```mermaid
flowchart LR
    shape["t, η, κ, δ, λ"] --> input["9 inputs, normalised"]
    angle["sin α, cos α, sin 2α"] --> input
    reynolds["ln Re"] --> input
    input --> hidden["hidden layers, swish: 4 of 32, 6 of 64 or 4 of 128"]
    hidden --> coefficients["CL, ln CD, CM"]
    hidden --> converged["convergence logit"]
    hidden --> pressure["85 pressure coefficients"]
```

The angle of attack enters as its sine, cosine and the sine of twice it, so the network is periodic over the circle and smooth at ±180°. The Reynolds number enters as its logarithm. Each input is normalised by the mean and standard deviation of the training data. The leading-edge tension `phi` is not an input: the CFD holds it at 0.65.

The network is trained in three sizes, which the `model_size` keyword of [`coefficients`](@ref) and [`pressure_distribution`](@ref) chooses between: `:small` has four hidden layers of 32 swish units and 6 425 weights, `:medium` six of 64 and 27 225, and `:large`, the default, four of 128 and 62 297. Each gives 89 linear outputs: the lift coefficient, the logarithm of the drag coefficient, which keeps drag positive, the moment coefficient, the logit of the probability that the CFD converged, and the pressure at 37 tube angles and 24 positions on each canopy face. The `confidence` is that probability times a penalty that falls from one to zero as the inputs leave the [trained range](shape.md#Trained-range).

## Training data

The CFD of Masure's MSc thesis covers 3 456 profile shapes at 13 angles of attack from -10° to 22° and Reynolds numbers of 1e6, 5e6 and 2e7: 134 771 cases, of which 125 801 converged. Whole shapes, with all their angles and Reynolds numbers, are split into 75 % for training, 10 % for validation and 15 % held out for testing, so the test measures shapes the network never saw. The validation shapes alone choose what is tuned. Each run keeps the epoch with the lowest validation loss on the coefficients and the pressure. Each size ships the training seed with the lowest such loss among those that pass the package's tests. The sizes stop at four layers of 128 because four of 256 was no more accurate in lift, drag or moment on the validation shapes.

Training minimises a Huber loss on the normalised coefficients and the pressure, with a cross-entropy on convergence, by Adam with decoupled weight decay over 1000 epochs, the learning rate falling along a cosine from 2e-3 to 1e-5. The training code is in `scripts/` of the repository. It needs the CFD data, which is not part of the repository; it will be available from its Zenodo deposit, <https://doi.org/10.5281/zenodo.16925833>, so anyone can retrain the network.

## Where there is no CFD

The CFD covers 13 angles of attack from -10° to 22°. Two kinds of points stand in for it elsewhere in each training polar. Past the CFD's angles, points over the rest of the circle follow Truong's separated-flow model, [`post_stall_coefficients`](@ref), offset to meet the polar's last converged CFD values and decaying back to the model away from them. Between neighbouring CFD angles more than 1.5° apart, a point on a shape-preserving interpolation of the polar keeps the network's lift from dipping where the CFD's rises.

![One training polar: the CFD, the interpolated and the post-stall points, and the network](assets/training_points.png)

Over the whole circle, a profile's polar is the CFD's inside the shaded band and the separated-flow model's outside it. The `confidence` there is the network's probability that the CFD converged times ``e^{-(d/5^\circ)^2}``, `d` being how far the angle of attack lies outside -10° to 22°. That probability is trained to fall as ``e^{-(d/3^\circ)^2}`` from the polar's convergence at its last CFD angle, so the confidence falls gradually from the CFD's edge: about 0.55 at 2° outside, 0.09 at 4° and close to zero from 6°, over most of the circle.

```@example method
using CairoMakie, LeadingFoil, MakieControlPlots
CairoMakie.activate!(type = "png")
profile = LEIProfile(t = 0.1, eta = 0.2, kappa = 0.1, delta = -2, lambda = 0.2)
plot_polars(profile, [1e6, 5e6, 2e7])
```

## Accuracy

On the 518 held-out shapes, 18 804 converged CFD cases, the default network's mean absolute error is 0.0099 in lift, 0.00135 in drag and 0.0016 in moment coefficient. Masure's Extra-Trees regression, refitted on the same training and validation shapes, misses by 0.029, 0.0041 and 0.0042: the network's errors are 2.1 to 5.2 times smaller in every coefficient, Reynolds number and angle band. The [home page](index.md#How-good-it-is) shows every size beside the trees. Integrated on the profile's shape, the network's pressure gives back its own lift within 0.006 and moment within 0.0013 for half the held-out cases, as the [pressure page](pressure.md) says in full.

## Limits

- Inside the trained range the network interpolates between CFD shapes. Outside it, in shape, angle of attack or Reynolds number, it extrapolates, and `confidence` falls towards zero: treat the coefficients there as plausible rather than accurate.
- Past the CFD's angles of attack the coefficients are a separated-flow model joined to the CFD, not CFD. The pressure is not trained there at all.
- `phi` is not learned: every CFD shape has `phi = 0.65`, and the network gives the same result for any other value, with a lower `confidence`.
- The CFD is two-dimensional and steady, of a rigid profile; it does not see the canopy deform, three-dimensional flow or unsteady stall.
