"""
    network_target(cl, cd, cm)

The first three network outputs that stand for `cl`, `cd` and `cm`; the fourth output is
the logit of the probability that the CFD converged.
"""
network_target(cl, cd, cm) = [cl, log(cd), cm]

"""
    trained_confidence(logit, profile, alpha, Re)

The probability of convergence the network gives as `logit`, decaying with the distance of
`profile`, `alpha` [deg] and `Re` outside the trained data.
"""
trained_confidence(logit, profile::LEIProfile, alpha, Re) =
    sigmoid(logit) * exp(-alpha_excess(alpha) - shape_excess(profile, Re))

"""
    coefficients(profile, alpha, Re; model_size=:large, network)
        -> (; cl, cd, cm, confidence)

Lift, drag and quarter-chord pitching moment coefficients (nose up positive) of `profile`
at angle of attack `alpha` [deg] and Reynolds number `Re`, with the `confidence` in [0, 1]:
the predicted probability that the CFD converged there, decaying outside the trained data.
Valid over the whole circle of `alpha`: past the CFD's angles of attack the network was
trained on [`post_stall_coefficients`](@ref) joined to each profile's last CFD values.
`model_size`, one of [`MODEL_SIZES`](@ref), trades speed for accuracy; `network` replaces
the trained network of that size.
"""
function coefficients(profile::LEIProfile, alpha, Re;
        model_size::Symbol = DEFAULT_MODEL_SIZE, network::Network = NETWORKS[model_size])
    output = network_output(network, network_input(profile, alpha, Re))
    cl, cd, cm = output[1], exp(output[2]), output[3]
    return (; cl, cd, cm, confidence = trained_confidence(output[4], profile, alpha, Re))
end
