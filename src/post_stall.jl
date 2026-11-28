"""
    post_stall_coefficients(alpha, Re) -> (; cl, cd, cm)

Lift, drag and quarter-chord moment coefficients of a fully separated thin profile at
`alpha` [deg]: Truong's normal and tangential force model, a turbulent flat-plate skin
friction, and a centre of pressure moving from 0.325 to 0.5 chord as `alpha` goes to 90°.
"""
function post_stall_coefficients(alpha, Re)
    cos_alpha, sin_alpha = cosd(alpha), sind(alpha)
    cd_90 = 2.08 + 0.0836 * cos_alpha + 0.406 * cos_alpha^2
    normal = cd_90 * sin_alpha
    tangential = (0.090 - 0.178 * cos_alpha - 0.298 * cos_alpha^3) * sin_alpha^2
    cl = normal * cos_alpha + tangential * sin_alpha
    cd = normal * sin_alpha - tangential * cos_alpha + 0.074 / Re^0.2
    cm = -normal * (0.25 - 0.175 * cos_alpha)
    return (; cl, cd, cm)
end
