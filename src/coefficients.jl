"""
    network_target(cl, cd, cm)

The first three network outputs that stand for `cl`, `cd` and `cm`; the fourth output is
the logit of the probability that the CFD converged.
"""
network_target(cl, cd, cm) = [cl, log(cd), cm]

"""
    sigmoid(x)

The logistic function, `1 / (1 + exp(-x))`.
"""
sigmoid(x) = 1 / (1 + exp(-x))

"""
    coefficients(profile, alpha, Re; network=NETWORK) -> (; cl, cd, cm, confidence)

Lift, drag and quarter-chord pitching moment coefficients (nose up positive) of `profile`
at angle of attack `alpha` [deg] and Reynolds number `Re`, with the `confidence` in [0, 1]:
the predicted probability that the CFD converged there, decaying outside the trained data.
Valid over the whole circle of `alpha`: past the CFD's angles of attack the network was
trained on [`post_stall_coefficients`](@ref) joined to each profile's last CFD values.
"""
function coefficients(profile::LEIProfile, alpha, Re; network::Network = NETWORK)
    output = network_output(network, network_input(profile, alpha, Re))
    cl, cd, cm = output[1], exp(output[2]), output[3]
    confidence = sigmoid(output[4]) * exp(-alpha_excess(alpha) - shape_excess(profile, Re))
    return (; cl, cd, cm, confidence)
end
