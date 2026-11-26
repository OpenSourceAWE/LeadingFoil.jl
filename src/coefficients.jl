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
Past the trained angles of attack the network is held at the nearest trained angle, and the
result is [`post_stall_coefficients`](@ref) plus its difference from the network there,
fading as `cos²(alpha)` to none at 90°.
"""
function coefficients(profile::LEIProfile, alpha, Re; network::Network = NETWORK)
    trained = clamp(alpha, TRAINED_RANGE.alpha.low, TRAINED_RANGE.alpha.high)
    output = network_output(network, network_input(profile, trained, Re))
    separated = post_stall_coefficients(alpha, Re)
    separated_edge = post_stall_coefficients(trained, Re)
    join = (max(cosd(alpha), zero(alpha)) / cosd(trained))^2
    cl = separated.cl + (output[1] - separated_edge.cl) * join
    cd = separated.cd * exp((output[2] - log(separated_edge.cd)) * join)
    cm = separated.cm + (output[3] - separated_edge.cm) * join
    confidence = sigmoid(output[4]) * exp(-alpha_excess(alpha) - shape_excess(profile, Re))
    return (; cl, cd, cm, confidence)
end
