/* The polar, the pressure and the outline of one profile. */
#include <stdio.h>
#include <stdlib.h>

#include "leadingfoil.h"

enum { ANGLES = 4, TUBE_POINTS = 80 };

int main(void) {
    const struct leadingfoil_profile profile = {
        .t = 0.1, .eta = 0.2, .kappa = 0.1, .delta = -2, .lambda = 0.2, .phi = 0.65};
    const double alpha[ANGLES] = {0, 5, 10, 15}; /* [deg] */

    double cl[ANGLES], cd[ANGLES], confidence[ANGLES];
    double upper[ANGLES][LEADINGFOIL_CANOPY_STATIONS];
    const struct leadingfoil_result result = {
        .cl = cl, .cd = cd, .confidence = confidence, .upper = upper[0]};
    if (leadingfoil_evaluate(&profile, LEADINGFOIL_LARGE, 5e6, ANGLES, alpha, &result))
        return EXIT_FAILURE;
    for (int i = 0; i < ANGLES; i++)
        printf("%4.0f deg: cl %.3f, cd %.4f, confidence %.2f\n", alpha[i], cl[i], cd[i],
               confidence[i]);

    double tube_angles[LEADINGFOIL_TUBE_STATIONS], stations[LEADINGFOIL_CANOPY_STATIONS];
    leadingfoil_pressure_stations(tube_angles, stations);
    printf("cp %.3f on the upper face at x = %.2f and 10 deg\n", upper[2][12], stations[12]);

    const int canopy_points = leadingfoil_canopy_points(TUBE_POINTS);
    double tube_x[TUBE_POINTS], tube_y[TUBE_POINTS];
    double *canopy_x = malloc(canopy_points * sizeof *canopy_x);
    double *canopy_y = malloc(canopy_points * sizeof *canopy_y);
    if (!canopy_x || !canopy_y ||
        leadingfoil_shape(&profile, TUBE_POINTS, tube_x, tube_y, canopy_x, canopy_y))
        return EXIT_FAILURE;
    printf("the canopy leaves the tube at (%.3f, %.3f)\n", canopy_x[0], canopy_y[0]);
    free(canopy_x);
    free(canopy_y);
    return EXIT_SUCCESS;
}
