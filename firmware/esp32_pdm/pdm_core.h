/* Portable core of the motor monitor: plain C, no Arduino calls, so the same code runs on the ESP32
 * and in the Python tests (compiled with gcc), which check it against the Python reference.
 *
 *   pdm_features      1 s window of vibration + current -> 13 features (same as src/pdm/rig.py)
 *   pdm_health        fuzzy Mamdani health % and speed % (same as src/pdm/rig_health.py)
 *   pdm_simulate      a simulated window, for Wokwi where there is no real motor
 *
 * The Decision Tree itself is generated into model.h by `python -m pdm.export_c`.
 */
#ifndef PDM_CORE_H
#define PDM_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PDM_FS 1024 /* sampling rate (Hz) */
#define PDM_N 1024  /* samples per window (1 s) */
#define PDM_N_FEATURES 13
#define PDM_N_STATES 6
#define PDM_COMMUTATOR_SEGMENTS 7 /* current ripples 7 times per revolution */
#define PDM_RIPPLE_LO_HZ 40
#define PDM_RIPPLE_HI_HZ 260

/* Feature order: must match RIG_FEATURES in src/pdm/rig.py */
enum {
  F_VIB_RMS, F_VIB_PEAK, F_VIB_CREST, F_VIB_KURTOSIS,
  F_BAND_SUB, F_BAND_1X, F_BAND_2X, F_BAND_3X, F_BAND_MID, F_BAND_HIGH,
  F_CUR_MEAN, F_CUR_RIPPLE, F_SPEED_RPM
};

/* State order: must match STATES in src/pdm/rig.py */
enum { S_NORMAL, S_IMBALANCE, S_MISALIGNMENT, S_LOOSENESS, S_FRICTION, S_OVERLOAD };
extern const char *const PDM_STATE_NAMES[PDM_N_STATES];
extern const char *const PDM_ACTIONS[PDM_N_STATES];

/* vib and cur hold PDM_N samples each; out receives PDM_N_FEATURES values. */
void pdm_features(const float *vib, const float *cur, float *out);

/* Fuzzy health. vib_rms in g, load = mean current / nominal current, fault = tree confidence of a
 * non-normal state (0 when the tree says normal). Outputs health and speed in %. */
void pdm_health(float vib_rms, float load, float fault, float *health, float *speed);
const char *pdm_level(float health); /* "healthy" (>= 70), "warning" (>= 40) or "critical" */

/* Simulated window. speed_factor = commanded speed / full speed (1.0 = full): the firmware's own
 * PWM command feeds back into the simulated motor. Imbalance force grows with speed squared. */
typedef struct { uint32_t s; } pdm_rng;
void pdm_seed(pdm_rng *r, uint32_t seed);
float pdm_uniform(pdm_rng *r, float lo, float hi);
float pdm_gauss(pdm_rng *r);
void pdm_simulate(int state, float severity, float speed_factor, pdm_rng *r, float *vib, float *cur);

#ifdef __cplusplus
}
#endif
#endif
