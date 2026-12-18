/* Portable core of the motor monitor. See pdm_core.h. */
#include "pdm_core.h"

#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const char *const PDM_STATE_NAMES[PDM_N_STATES] = {
    "normal", "imbalance", "misalignment", "looseness", "friction", "overload"};
const char *const PDM_ACTIONS[PDM_N_STATES] = {
    "none", "balance the rotor", "realign the coupling", "tighten the mounting",
    "lubricate / inspect the bearings", "reduce the load"};

/* ---------- FFT: in-place iterative radix-2, n must be a power of two ---------- */

static void fft(float *re, float *im, int n) {
  for (int i = 1, j = 0; i < n; i++) { /* bit-reversal permutation */
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      float t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (int len = 2; len <= n; len <<= 1) {
    double ang = -2.0 * M_PI / len;
    for (int i = 0; i < n; i += len) {
      for (int k = 0; k < len / 2; k++) {
        float wr = (float)cos(ang * k), wi = (float)sin(ang * k);
        float ur = re[i + k], ui = im[i + k];
        float vr = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
        float vi = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
      }
    }
  }
}

/* ---------- features (same maths as window_features in src/pdm/rig.py) ---------- */

static float re_buf[PDM_N], im_buf[PDM_N]; /* static: 8 KB kept off the small ESP32 task stack */

void pdm_features(const float *vib, const float *cur, float *out) {
  double sum = 0, sq = 0, peak = 0;
  for (int i = 0; i < PDM_N; i++) {
    sum += vib[i];
    sq += (double)vib[i] * vib[i];
    if (fabs(vib[i]) > peak) peak = fabs(vib[i]);
  }
  double mean = sum / PDM_N, rms = sqrt(sq / PDM_N), m2 = 0, m4 = 0;
  for (int i = 0; i < PDM_N; i++) {
    double c = vib[i] - mean, c2 = c * c;
    m2 += c2; m4 += c2 * c2;
  }
  m2 /= PDM_N; m4 /= PDM_N;
  out[F_VIB_RMS] = (float)rms;
  out[F_VIB_PEAK] = (float)peak;
  out[F_VIB_CREST] = (float)(peak / (rms > 1e-12 ? rms : 1e-12));
  out[F_VIB_KURTOSIS] = (float)(m4 / (m2 * m2 > 1e-12 ? m2 * m2 : 1e-12));

  /* Hann window (numpy.hanning: symmetric, N points) */
  double wsum2 = 0;
  for (int i = 0; i < PDM_N; i++) {
    double w = 0.5 - 0.5 * cos(2.0 * M_PI * i / (PDM_N - 1));
    wsum2 += w * w;
  }

  /* 1) running speed from the current: commutator ripple frequency / 7 (no speed sensor needed) */
  double cmean = 0;
  for (int i = 0; i < PDM_N; i++) cmean += cur[i];
  cmean /= PDM_N;
  for (int i = 0; i < PDM_N; i++) {
    re_buf[i] = (float)((cur[i] - cmean) * (0.5 - 0.5 * cos(2.0 * M_PI * i / (PDM_N - 1))));
    im_buf[i] = 0;
  }
  fft(re_buf, im_buf, PDM_N);
  int best = -1;
  double best_mag = -1;
  for (int k = 0; k <= PDM_N / 2; k++) {
    double fk = (double)k * PDM_FS / PDM_N;
    if (fk < PDM_RIPPLE_LO_HZ || fk >= PDM_RIPPLE_HI_HZ) continue;
    double mag = (double)re_buf[k] * re_buf[k] + (double)im_buf[k] * im_buf[k];
    if (mag > best_mag) { best_mag = mag; best = k; }
  }
  double speed_hz = ((double)best * PDM_FS / PDM_N) / PDM_COMMUTATOR_SEGMENTS;
  out[F_SPEED_RPM] = (float)(speed_hz * 60);

  /* 2) vibration spectrum, band RMS by Parseval. Bands in orders follow the speed (order tracking). */
  for (int i = 0; i < PDM_N; i++) {
    re_buf[i] = (float)(vib[i] * (0.5 - 0.5 * cos(2.0 * M_PI * i / (PDM_N - 1))));
    im_buf[i] = 0;
  }
  fft(re_buf, im_buf, PDM_N);
  /* sub, 1x, 2x, 3x, mid in orders; high in Hz (same as BANDS in src/pdm/rig.py) */
  static const double lo[6] = {0.3, 0.8, 1.8, 2.8, 3.5, 200}, hi[6] = {0.7, 1.2, 2.2, 3.2, 6.5, 500};
  double scale = 2.0 / (wsum2 * PDM_N);
  for (int b = 0; b < 6; b++) {
    double l = b < 5 ? lo[b] * speed_hz : lo[b], h = b < 5 ? hi[b] * speed_hz : hi[b], e = 0;
    for (int k = 0; k <= PDM_N / 2; k++) {
      double fk = (double)k * PDM_FS / PDM_N;
      if (fk >= l && fk < h) e += (double)re_buf[k] * re_buf[k] + (double)im_buf[k] * im_buf[k];
    }
    out[F_BAND_SUB + b] = (float)sqrt(e * scale);
  }

  double cs = 0, cq = 0;
  for (int i = 0; i < PDM_N; i++) cs += cur[i];
  double cm = cs / PDM_N;
  for (int i = 0; i < PDM_N; i++) cq += (cur[i] - cm) * (cur[i] - cm);
  out[F_CUR_MEAN] = (float)cm;
  out[F_CUR_RIPPLE] = (float)sqrt(cq / PDM_N);
}

/* ---------- fuzzy health (same rules and steps as src/pdm/rig_health.py) ---------- */

static float trap(float x, float a, float b, float c, float d) {
  float up = (b == a) ? 1.0f : (x - a) / (b - a);
  float down = (d == c) ? 1.0f : (d - x) / (d - c);
  up = up < 0 ? 0 : (up > 1 ? 1 : up);
  down = down < 0 ? 0 : (down > 1 ? 1 : down);
  return up < down ? up : down;
}

static float minf(float a, float b) { return a < b ? a : b; }
static float maxf(float a, float b) { return a > b ? a : b; }

typedef struct { float a, b, c, d; } mf;
static const mf HEALTH_MF[3] = {{0, 0, 20, 40}, {25, 50, 50, 75}, {60, 80, 100, 100}};
static const mf SPEED_MF[3] = {{0, 0, 5, 15}, {20, 50, 50, 80}, {70, 90, 100, 100}};

static float centroid(const mf *sets, const float *w) {
  double num = 0, den = 0;
  for (int x = 0; x <= 100; x++) {
    float agg = 0;
    for (int t = 0; t < 3; t++)
      agg = maxf(agg, minf(w[t], trap((float)x, sets[t].a, sets[t].b, sets[t].c, sets[t].d)));
    num += agg * x;
    den += agg;
  }
  return den > 0 ? (float)(num / den) : 50.0f;
}

void pdm_health(float vib_rms, float load, float fault, float *health, float *speed) {
  float vib_good = trap(vib_rms, 0.0f, 0.0f, 0.06f, 0.10f);
  float vib_rough = trap(vib_rms, 0.06f, 0.12f, 0.12f, 0.20f);
  float vib_bad = trap(vib_rms, 0.15f, 0.25f, 99, 99);
  float load_normal = trap(load, 0.0f, 0.0f, 1.2f, 1.3f);
  float load_high = trap(load, 1.2f, 1.4f, 1.4f, 1.6f);
  float load_vhigh = trap(load, 1.5f, 1.7f, 99, 99);
  float fault_no = trap(fault, 0.0f, 0.0f, 0.2f, 0.5f);
  float fault_yes = trap(fault, 0.5f, 0.8f, 99, 99);

  /* index 0/1/2 = critical/warning/healthy and stop/reduce/normal */
  float h[3] = {0, 0, 0}, s[3] = {0, 0, 0}, w;
  w = minf(minf(vib_good, load_normal), fault_no); h[2] = maxf(h[2], w); s[2] = maxf(s[2], w);
  w = minf(minf(vib_good, load_normal), fault_yes); h[1] = maxf(h[1], w); s[1] = maxf(s[1], w);
  w = vib_rough; h[1] = maxf(h[1], w); s[1] = maxf(s[1], w);
  w = vib_bad; h[0] = maxf(h[0], w); s[0] = maxf(s[0], w);
  w = load_high; h[1] = maxf(h[1], w); s[1] = maxf(s[1], w);
  w = load_vhigh; h[0] = maxf(h[0], w); s[1] = maxf(s[1], w);

  *health = centroid(HEALTH_MF, h);
  *speed = centroid(SPEED_MF, s);
}

const char *pdm_level(float health) {
  return health >= 70 ? "healthy" : (health >= 40 ? "warning" : "critical");
}

int pdm_level_code(const char *level) { return level[0] == 'c' ? 2 : (level[0] == 'w' ? 1 : 0); }

int pdm_alarm(int level, uint32_t ms) {
  if (level == 1) return ms < PDM_ALARM_WARNING_MS && ms % 2000u < 150u;
  if (level == 2) return ms < PDM_ALARM_LOUD_MS ? ms % 500u < 300u : ms % 10000u < 200u;
  return 0;
}

/* ---------- simulator (same signatures as simulate_window in src/pdm/rig.py) ---------- */

void pdm_seed(pdm_rng *r, uint32_t seed) { r->s = seed ? seed : 0x9E3779B9u; }

static uint32_t next_u32(pdm_rng *r) { /* xorshift32 */
  uint32_t x = r->s;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  return r->s = x;
}

float pdm_uniform(pdm_rng *r, float lo, float hi) {
  return lo + (hi - lo) * (float)((next_u32(r) >> 8) * (1.0 / 16777216.0));
}

float pdm_gauss(pdm_rng *r) { /* Box-Muller */
  float u1 = pdm_uniform(r, 1e-7f, 1.0f), u2 = pdm_uniform(r, 0.0f, 1.0f);
  return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

static void add_tone(float *v, float order, float amp, float f, pdm_rng *r) {
  float ph = pdm_uniform(r, 0, 2.0f * (float)M_PI);
  for (int i = 0; i < PDM_N; i++) v[i] += amp * sinf(2.0f * (float)M_PI * order * f * i / PDM_FS + ph);
}

void pdm_simulate(int state, float sev, float speed_factor, pdm_rng *r, float *vib, float *cur) {
  float rpm = pdm_uniform(r, 1200, 1800) * speed_factor;
  float current = pdm_uniform(r, 1.0f, 1.4f);
  if (state == S_FRICTION) { rpm *= 1 - 0.04f * sev; current *= 1 + 0.25f * sev; }
  if (state == S_OVERLOAD) { rpm *= 1 - 0.10f * sev; current *= 1 + 0.70f * sev; }
  float f = rpm / 60.0f, sf2 = speed_factor * speed_factor;

  float noise = pdm_uniform(r, 0.015f, 0.03f);
  for (int i = 0; i < PDM_N; i++) vib[i] = noise * pdm_gauss(r);
  add_tone(vib, 1, pdm_uniform(r, 0.02f, 0.08f), f, r);
  switch (state) {
    case S_IMBALANCE: add_tone(vib, 1, 0.4f * sev * sf2, f, r); break; /* force ~ speed^2 */
    case S_MISALIGNMENT:
      add_tone(vib, 2, 0.35f * sev, f, r); add_tone(vib, 1, 0.1f * sev, f, r);
      add_tone(vib, 3, 0.08f * sev, f, r); break;
    case S_LOOSENESS: {
      for (int k = 1; k <= 8; k++) add_tone(vib, (float)k, 0.12f * sev / sqrtf((float)k), f, r);
      add_tone(vib, 0.5f, 0.06f * sev, f, r);
      float mx = vib[0];
      for (int i = 1; i < PDM_N; i++) if (vib[i] > mx) mx = vib[i];
      for (int i = 0; i < PDM_N; i++) if (vib[i] > 0.6f * mx) vib[i] = 0.6f * mx; /* clipped peaks */
      break;
    }
    case S_FRICTION: {
      float prev = pdm_gauss(r);
      for (int i = 0; i < PDM_N; i++) { /* high-pass noise, modulated once per turn */
        float g = pdm_gauss(r);
        vib[i] += 0.12f * sev * (g - prev) * (1 + 0.5f * sinf(2.0f * (float)M_PI * f * i / PDM_FS));
        prev = g;
      }
      break;
    }
    case S_OVERLOAD: add_tone(vib, 1, 0.05f * sev, f, r); break;
    default: break;
  }
  double m = 0;
  for (int i = 0; i < PDM_N; i++) m += vib[i];
  m /= PDM_N;
  for (int i = 0; i < PDM_N; i++) vib[i] -= (float)m;

  for (int i = 0; i < PDM_N; i++) {
    float t = (float)i / PDM_FS;
    cur[i] = current + 0.05f * current * sinf(2.0f * (float)M_PI * 7 * f * t) + 0.03f * pdm_gauss(r);
    if (state == S_IMBALANCE || state == S_MISALIGNMENT) cur[i] += 0.03f * sev * sinf(2.0f * (float)M_PI * f * t);
  }
}

void pdm_simulate_stopped(pdm_rng *r, float *vib, float *cur) {
  for (int i = 0; i < PDM_N; i++) {
    vib[i] = 0.01f * pdm_gauss(r);
    cur[i] = 0.03f * pdm_gauss(r);
  }
}

/* ---------- stream line ---------- */

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static int b64_samples(char *out, const float *x, float scale) {
  unsigned char b[3];
  int n = 0, k = 0;
  for (int i = 0; i < PDM_N; i++) {
    float v = x[i] * scale;
    int16_t q = (int16_t)(v > 32767.0f ? 32767 : v < -32768.0f ? -32768 : (v < 0 ? v - 0.5f : v + 0.5f));
    unsigned char bytes[2] = {(unsigned char)(q & 0xFF), (unsigned char)((uint16_t)q >> 8)};
    for (int j = 0; j < 2; j++) {
      b[k++] = bytes[j];
      if (k == 3) {
        out[n++] = B64[b[0] >> 2];
        out[n++] = B64[((b[0] & 3) << 4) | (b[1] >> 4)];
        out[n++] = B64[((b[1] & 15) << 2) | (b[2] >> 6)];
        out[n++] = B64[b[2] & 63];
        k = 0;
      }
    }
  }
  if (k) { /* 2,048 bytes = 682 x 3 + 2: one padded group */
    if (k == 1) b[1] = 0;
    out[n++] = B64[b[0] >> 2];
    out[n++] = B64[((b[0] & 3) << 4) | (b[1] >> 4)];
    out[n++] = k == 2 ? B64[(b[1] & 15) << 2] : '=';
    out[n++] = '=';
  }
  return n;
}

int pdm_stream_line(char *buf, int size, uint32_t t, int state, float confidence, float health,
                    float speed_cmd, int stopped, int ack, const float *vib, const float *cur) {
  if (size < PDM_STREAM_MAX) return 0;
  int n = snprintf(buf, (size_t)size,
                   "PDM {\"t\":%lu,\"state\":%d,\"conf\":%.4f,\"health\":%.2f,\"speed\":%.2f,"
                   "\"stopped\":%d,\"ack\":%d,\"fs\":%d,\"vs\":%.0f,\"cs\":%.0f,\"vib\":\"",
                   (unsigned long)t, state, confidence, health, speed_cmd, stopped, ack, PDM_FS,
                   PDM_VIB_SCALE, PDM_CUR_SCALE);
  n += b64_samples(buf + n, vib, PDM_VIB_SCALE);
  n += snprintf(buf + n, (size_t)(size - n), "\",\"cur\":\"");
  n += b64_samples(buf + n, cur, PDM_CUR_SCALE);
  n += snprintf(buf + n, (size_t)(size - n), "\"}\n");
  return n;
}
