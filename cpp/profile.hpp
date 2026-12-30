/// What the network and the shape of a profile share.
#pragma once

#include <cmath>
#include <numbers>

#include "leadingfoil.h"

namespace leadingfoil {

constexpr double DEGREE = std::numbers::pi / 180; ///< [rad]

inline bool is_valid(const leadingfoil_profile &profile) {
    return profile.t > 0 && profile.t <= 1 && std::isfinite(profile.eta) &&
           std::isfinite(profile.kappa) && std::isfinite(profile.delta) &&
           std::isfinite(profile.lambda) && std::isfinite(profile.phi);
}

} // namespace leadingfoil
