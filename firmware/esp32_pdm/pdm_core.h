/* Portable core of the motor monitor: plain C, no Arduino calls, so the same code runs on the ESP32
 * and in the Python tests (compiled with gcc), which check it against the Python reference.
 *
 *   pdm_features      1 s window of vibration + current -> 13 features (same as src/pdm/rig.py)
 *   pdm_health        fuzzy Mamdani health % and speed % (same as src/pdm/rig_health.py)
 *   pdm_simulate      a simulated window, for Wokwi where there is no real motor
 *   pdm_alarm         the buzzer pattern that warns the workers on site (warning / critical)
 *   pdm_stream_line   one machine-readable line with the decision and the raw window, read on the PC
 *                     by src/pdm/rig_stream.py (dashboard, recording real data for retraining)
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
/* A stopped motor: sensor noise only, no current. */
void pdm_simulate_stopped(pdm_rng *r, float *vib, float *cur);

/* Local alarm for the workers next to the machine. level: 0 healthy, 1 warning, 2 critical (or stopped);
 * ms = time since this level started. Returns 1 when the buzzer must sound.
 *   warning:  one short beep (150 ms) every 2 s, for 30 s, then silent (the yellow LED stays on)
 *   critical: fast alarm (300 ms on / 200 ms off) for 60 s, then a 200 ms reminder every 10 s
 *             until RESET (the red LED stays on) */
#define PDM_ALARM_WARNING_MS 30000u
#define PDM_ALARM_LOUD_MS 60000u
int pdm_alarm(int level, uint32_t ms);
int pdm_level_code(const char *level); /* "healthy" 0, "warning" 1, "critical" 2 */

/* Stream line: "PDM {json}\n" with t, state, confidence, health, speed command, stopped flag, ACK flag
 * (a worker silenced the alarm) and the raw window as base64 little-endian int16 (vibration x PDM_VIB_SCALE, current x PDM_CUR_SCALE).
 * state < 0 means no prediction (motor stopped). Returns the length written (0 if buf too small). */
#define PDM_VIB_SCALE 8192.0f /* counts per g: +-4 g */
#define PDM_CUR_SCALE 1000.0f /* counts per A: +-32 A */
#define PDM_STREAM_MAX 6000   /* enough for 2 x 2,732 base64 characters + the fields */
int pdm_stream_line(char *buf, int size, uint32_t t, int state, float confidence, float health,
                    float speed_cmd, int stopped, int ack, const float *vib, const float *cur);

#ifdef __cplusplus
}
#endif
#endif
