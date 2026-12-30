/* LeadingFoil as C functions: the aerodynamic coefficients, the surface pressure and the shape of
 * leading-edge-inflatable kite profiles, from the networks LeadingFoil.jl trained on the CFD of
 * K. R. G. Masure (MSc thesis, TU Delft, 2025). The networks are part of the library.
 *
 * Lengths are relative to the chord and angles in degrees. The functions return a
 * `leadingfoil_status` and write nothing unless it is LEADINGFOIL_OK. They keep no state, so
 * several threads may call them at once. */
#ifndef LEADINGFOIL_H
#define LEADINGFOIL_H

#ifdef __cplusplus
extern "C" {
#endif

enum leadingfoil_status {
    LEADINGFOIL_OK = 0,
    LEADINGFOIL_INVALID_ARGUMENT = 1 /* not finite, or outside what the function takes */
};

/* The trained networks, from the fastest to the most accurate. */
enum leadingfoil_size { LEADINGFOIL_SMALL = 0, LEADINGFOIL_MEDIUM = 1, LEADINGFOIL_LARGE = 2 };

/* The shape of a profile in the parameters of Masure's thesis. */
struct leadingfoil_profile {
    double t;      /* tube diameter, above 0 and at most 1 */
    double eta;    /* chordwise position of maximum camber */
    double kappa;  /* height of maximum camber */
    double delta;  /* trailing-edge reflex angle [deg] */
    double lambda; /* camber tension */
    double phi;    /* leading-edge tension; the networks were trained at 0.65 */
};

enum {
    LEADINGFOIL_TUBE_STATIONS = 37,  /* of the pressure round the tube */
    LEADINGFOIL_CANOPY_STATIONS = 24 /* of the pressure on each canopy face */
};

/* What `leadingfoil_evaluate` fills in for `n` angles of attack; any array may be NULL. The
 * pressure coefficients at all stations of the first angle come first, then those of the second. A
 * station beyond where the surface ends for the profile holds the value at that end. */
struct leadingfoil_result {
    double *cl, *cd, *cm;   /* (n) lift, drag and quarter-chord moment, nose up positive */
    double *confidence;     /* (n) from 0 to 1, falling to 0 outside the trained data */
    double *tube;           /* (LEADINGFOIL_TUBE_STATIONS, n) */
    double *upper, *lower;  /* (LEADINGFOIL_CANOPY_STATIONS, n) on the canopy's faces */
};

/* Evaluate a profile at the `n` angles of attack `alpha` [deg], over the whole circle, and at a
 * Reynolds number above 0. The pressure is trained from -10 to 22 degrees only. */
int leadingfoil_evaluate(const struct leadingfoil_profile *profile, enum leadingfoil_size size,
                         double reynolds, int n, const double *alpha,
                         const struct leadingfoil_result *result);

/* Where the pressure is given: `tube_angles` (LEADINGFOIL_TUBE_STATIONS) round the tube [deg], zero
 * at the leading edge and positive over the top, and `canopy_x` (LEADINGFOIL_CANOPY_STATIONS)
 * along the chord. */
void leadingfoil_pressure_stations(double *tube_angles, double *canopy_x);

/* How many points `leadingfoil_shape` gives the canopy where it gives the tube `n`, at least 2. */
int leadingfoil_canopy_points(int n);

/* The outline of a profile, its leading edge at (0, 0) and its trailing edge at (1, 0): the tube
 * in `n` points, at least 2, and the canopy from the tube to the trailing edge in
 * `leadingfoil_canopy_points(n)`. */
int leadingfoil_shape(const struct leadingfoil_profile *profile, int n, double *tube_x,
                      double *tube_y, double *canopy_x, double *canopy_y);

#ifdef __cplusplus
}
#endif

#endif
