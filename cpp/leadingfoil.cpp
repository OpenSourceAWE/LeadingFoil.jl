#include "leadingfoil.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <span>
#include <utility>

#include "profile.hpp"

namespace leadingfoil {

namespace {

constexpr std::size_t INPUTS = 9;
constexpr std::size_t TUBE = LEADINGFOIL_TUBE_STATIONS, CANOPY = LEADINGFOIL_CANOPY_STATIONS;

/// Where each output of a network is found; the pressures follow the coefficients.
enum Output : std::size_t {
    LIFT,
    LOG_DRAG,
    MOMENT,
    CONVERGENCE, ///< the logit of the probability that the CFD converged
    TUBE_PRESSURE,
    UPPER_PRESSURE = TUBE_PRESSURE + TUBE,
    LOWER_PRESSURE = UPPER_PRESSURE + CANOPY,
    OUTPUTS = LOWER_PRESSURE + CANOPY
};

/// A fully connected layer, its weights output by output.
struct Layer {
    std::span<const double> weights, biases;

    constexpr std::size_t inputs() const { return weights.size() / biases.size(); }
    constexpr std::size_t outputs() const { return biases.size(); }
};

template <std::size_t WEIGHTS, std::size_t BIASES>
constexpr Layer layer(const double (&weights)[WEIGHTS], const double (&biases)[BIASES]) {
    static_assert(WEIGHTS % BIASES == 0);
    return {weights, biases};
}

/// Layers with a swish activation between them, on inputs and outputs normalised by the means and
/// scales of the training data.
struct Network {
    std::span<const Layer> layers;
    std::span<const double, INPUTS> input_mean, input_scale;
    std::span<const double, OUTPUTS> output_mean, output_scale;
};

#include "networks.hpp"

constexpr bool layers_fit(const Network &network) {
    std::size_t width = INPUTS;
    for (const Layer &layer : network.layers) {
        if (layer.inputs() != width) return false;
        width = layer.outputs();
    }
    return width == OUTPUTS;
}
static_assert(std::ranges::all_of(NETWORKS, layers_fit));

constexpr std::size_t widest_layer() {
    std::size_t width = INPUTS;
    for (const Network &network : NETWORKS)
        for (const Layer &layer : network.layers) width = std::max(width, layer.outputs());
    return width;
}

/// The sum of the products of two arrays, in lanes that compilers turn into vector instructions.
double dot(const double *left, const double *right, std::size_t size) {
    constexpr std::size_t LANES = 8;
    std::array<double, LANES> sums{};
    std::size_t i = 0;
    for (; i + LANES <= size; i += LANES)
        for (std::size_t lane = 0; lane < LANES; lane++)
            sums[lane] += left[i + lane] * right[i + lane];
    for (; i < size; i++) sums[0] += left[i] * right[i];
    return std::accumulate(sums.begin(), sums.end(), 0.0);
}

double swish(double x) { return x / (1 + std::exp(-x)); }

std::array<double, OUTPUTS> network_output(const Network &network,
                                           const std::array<double, INPUTS> &input) {
    std::array<double, widest_layer()> values, sums;
    for (std::size_t i = 0; i < INPUTS; i++)
        values[i] = (input[i] - network.input_mean[i]) / network.input_scale[i];
    for (const Layer &layer : network.layers) {
        for (std::size_t i = 0; i < layer.outputs(); i++)
            sums[i] = layer.biases[i] + dot(&layer.weights[i * layer.inputs()], values.data(),
                                            layer.inputs());
        if (&layer != &network.layers.back())
            std::transform(sums.begin(), sums.begin() + layer.outputs(), sums.begin(), swish);
        std::swap(values, sums);
    }
    std::array<double, OUTPUTS> output;
    for (std::size_t i = 0; i < OUTPUTS; i++)
        output[i] = network.output_mean[i] + network.output_scale[i] * values[i];
    return output;
}

/// Bounds of the training data, and the distance past each at which the penalty reaches one.
struct Range {
    double low, high, width;
};

namespace trained {
#include "trained_range.hpp"
}

/// The squared distance of `value` outside `range`, in units of its width.
double excess(double value, const Range &range) {
    double distance = std::max({range.low - value, value - range.high, 0.0}) / range.width;
    return distance * distance;
}

/// How far a shape and a Reynolds number lie outside the trained ones.
double shape_excess(const leadingfoil_profile &profile, double reynolds) {
    const Range kappa{std::max(trained::kappa.low, profile.t / 2),
                      std::min(trained::kappa.high, 2.5 * profile.t), trained::kappa.width};
    const Range log_reynolds{std::log(trained::Re.low), std::log(trained::Re.high),
                             trained::Re.width};
    return excess(profile.t, trained::t) + excess(profile.eta, trained::eta) +
           excess(profile.kappa, kappa) + excess(profile.delta, trained::delta) +
           excess(profile.lambda, trained::lambda) + excess(profile.phi, trained::phi) +
           excess(std::log(reynolds), log_reynolds);
}

/// Write `value` as element `i` of an array the caller may have left out.
void store(double *values, int i, double value) {
    if (values) values[i] = value;
}

/// Write the pressures from `first` on as column `i` of an array the caller may have left out.
void store(double *pressures, int i, const double *first, std::size_t stations) {
    if (pressures) std::copy_n(first, stations, pressures + i * stations);
}

} // namespace

} // namespace leadingfoil

using namespace leadingfoil;

int leadingfoil_evaluate(const leadingfoil_profile *profile, leadingfoil_size size,
                         double reynolds, int n, const double *alpha,
                         const leadingfoil_result *result) {
    if (!is_valid(*profile) || size < 0 || size >= std::ssize(NETWORKS) || !(reynolds > 0) ||
        !std::isfinite(reynolds) || n < 0 ||
        !std::all_of(alpha, alpha + n, [](double angle) { return std::isfinite(angle); }))
        return LEADINGFOIL_INVALID_ARGUMENT;

    const double outside = shape_excess(*profile, reynolds);
    for (int i = 0; i < n; i++) {
        const double degrees = std::remainder(alpha[i], 360), angle = degrees * DEGREE;
        const std::array<double, OUTPUTS> output = network_output(
            NETWORKS[size],
            {profile->t, profile->eta, profile->kappa, profile->delta, profile->lambda,
             std::sin(angle), std::cos(angle), std::sin(2 * angle), std::log(reynolds)});
        store(result->cl, i, output[LIFT]);
        store(result->cd, i, std::exp(output[LOG_DRAG]));
        store(result->cm, i, output[MOMENT]);
        store(result->confidence, i,
              std::exp(-outside - excess(degrees, trained::alpha)) /
                  (1 + std::exp(-output[CONVERGENCE])));
        store(result->tube, i, &output[TUBE_PRESSURE], TUBE);
        store(result->upper, i, &output[UPPER_PRESSURE], CANOPY);
        store(result->lower, i, &output[LOWER_PRESSURE], CANOPY);
    }
    return LEADINGFOIL_OK;
}

void leadingfoil_pressure_stations(double *tube_angles, double *canopy_x) {
    for (std::size_t i = 0; i < TUBE; i++) tube_angles[i] = -250 + 10.0 * i;
    for (std::size_t i = 0; i < CANOPY; i++)
        canopy_x[i] = 0.02 + 0.98 * (1 - std::cos(std::numbers::pi * i / (CANOPY - 1))) / 2;
}
