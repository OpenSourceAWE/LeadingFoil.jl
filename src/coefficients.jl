"""
    network_target(cl, cd, cm)

The first three network outputs that stand for `cl`, `cd` and `cm`; the fourth output is
the logit of the probability that the CFD converged.
"""
network_target(cl, cd, cm) = [cl, log(cd) + 3, 5cm]

"""
    sigmoid(x)

The logistic function, `1 / (1 + exp(-x))`.
"""
sigmoid(x) = 1 / (1 + exp(-x))

"""
    coefficients(profile, alpha, Re; network=LeadingFoil.NETWORK) -> (; cl, cd, cm, confidence)

Lift, drag and quarter-chord pitching moment coefficients (nose up positive) of `profile`
at angle of attack `alpha` [deg] and Reynolds number `Re`, with the `confidence` in [0, 1]:
the predicted probability that the CFD converged there, decaying outside the trained data. Past the trained angles of attack the
result blends smoothly into [`post_stall_coefficients`](@ref).
"""
function coefficients(profile::LEIProfile, alpha, Re; network::Network = NETWORK)
    output = network_output(network, network_input(profile, alpha, Re))
    separated = post_stall_coefficients(alpha, Re)
    attached = exp(-alpha_excess(alpha))
    cl = attached * output[1] + (1 - attached) * separated.cl
    cd = exp(attached * (output[2] - 3) + (1 - attached) * log(separated.cd))
    cm = attached * output[3] / 5 + (1 - attached) * separated.cm
    confidence = sigmoid(output[4]) * exp(-alpha_excess(alpha) - shape_excess(profile, Re))
    return (; cl, cd, cm, confidence)
end
