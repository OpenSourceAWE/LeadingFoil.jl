# Method

LeadingFoil follows the design of NeuralFoil: a small fully connected network, evaluated in plain Julia from weights committed to the repository, with no machine-learning framework at run time.

## Network

```mermaid
flowchart LR
    shape["t, η, κ, δ, λ"] --> input["9 inputs, normalised"]
    angle["sin α, cos α, sin 2α"] --> input
    reynolds["ln Re"] --> input
    input --> hidden["4 hidden layers of 64, swish"]
    hidden --> coefficients["CL, ln CD, CM"]
    hidden --> converged["convergence logit"]
    hidden --> pressure["85 pressure coefficients"]
```

The angle of attack enters as its sine, cosine and the sine of twice it, so the network is periodic over the circle and smooth at ±180°. The Reynolds number enters as its logarithm. Each input is normalised by the mean and standard deviation of the training data. The leading-edge tension `phi` is not an input: the CFD holds it at 0.65.

Four hidden layers of 64 swish units, about 19 000 weights in all, give 89 linear outputs: the lift coefficient, the logarithm of the drag coefficient, which keeps drag positive, the moment coefficient, the logit of the probability that the CFD converged, and the pressure at 37 tube angles and 24 positions on each canopy face. The `confidence` is that probability times a penalty that falls from one to zero as the inputs leave the [trained range](shape.md#Trained-range).

## Training data

The CFD of Masure's MSc thesis covers 3 456 profile shapes at 13 angles of attack from -10° to 22° and Reynolds numbers of 1e6, 5e6 and 2e7: 134 771 cases, of which 125 801 converged. Whole shapes, with all their angles and Reynolds numbers, are split into 75 % for training, 10 % for validation and 15 % held out for testing, so the test measures shapes the network never saw.

Two kinds of points are added to each training polar. Past the CFD's angles of attack, points over the rest of the circle follow Truong's separated-flow model, [`post_stall_coefficients`](@ref), offset to meet the polar's last converged CFD values and decaying back to the model away from them. Between neighbouring CFD angles more than 2° apart, a point on a shape-preserving interpolation of the polar keeps the network's lift from dipping where the CFD's rises.

![One training polar: the CFD, the interpolated and the post-stall points, and the network](assets/training_points.png)

Training minimises a Huber loss on the normalised coefficients and the pressure, with a cross-entropy on convergence, by Adam with decoupled weight decay over 1000 epochs, the learning rate falling along a cosine from 2e-3 to 1e-5. The training code is in `scripts/` of the repository. It needs the CFD data, which is not part of the repository; it will be available from its Zenodo deposit, <https://doi.org/10.5281/zenodo.16925833>, so anyone can retrain the network.

## Accuracy

On the 518 held-out shapes, 18 804 converged CFD cases, the mean absolute error is 0.012 in lift, 0.0015 in drag and 0.0019 in moment coefficient. Masure's Extra-Trees regression, refitted on the same training and validation shapes, misses by 0.029, 0.0041 and 0.0042: the network's errors are 1.7 to 4.5 times smaller in every coefficient, Reynolds number and angle band, as the [home page](index.md#How-good-it-is) shows. Integrated on the profile's shape, the network's pressure gives back its own lift within 0.007 and moment within 0.0016 for half the held-out cases, as the [pressure page](pressure.md) says in full.

## Limits

- Inside the trained range the network interpolates between CFD shapes. Outside it, in shape, angle of attack or Reynolds number, it extrapolates, and `confidence` falls towards zero: treat the coefficients there as plausible rather than accurate.
- Past the CFD's angles of attack the coefficients are a separated-flow model joined to the CFD, not CFD. The pressure is not trained there at all.
- `phi` is not learned: every CFD shape has `phi = 0.65`, and the network gives the same result for any other value, with a lower `confidence`.
- The CFD is two-dimensional and steady, of a rigid profile; it does not see the canopy deform, three-dimensional flow or unsteady stall.
