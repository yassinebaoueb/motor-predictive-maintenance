/* Test harness for the firmware core: reads numbers on stdin, prints results on stdout.
 * Built and driven by tests/test_firmware.py; not part of the firmware. Modes:
 *   features   reads N vibration then N current samples -> 13 features
 *   predict    reads 13 features per line              -> state index and confidence
 *   health     reads vib_rms load fault per line       -> health and speed
 *   simulate   args: state severity speed_factor seed count -> per window: 13 features, prediction
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "pdm_core.h"

static float vib[PDM_N], cur[PDM_N];

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  float f[PDM_N_FEATURES];
  if (!strcmp(argv[1], "features")) {
    for (int i = 0; i < PDM_N; i++) if (scanf("%f", &vib[i]) != 1) return 3;
    for (int i = 0; i < PDM_N; i++) if (scanf("%f", &cur[i]) != 1) return 3;
    pdm_features(vib, cur, f);
    for (int i = 0; i < PDM_N_FEATURES; i++) printf("%.9g ", f[i]);
    printf("\n");
  } else if (!strcmp(argv[1], "predict")) {
    for (;;) {
      for (int i = 0; i < PDM_N_FEATURES; i++) if (scanf("%f", &f[i]) != 1) return 0;
      float conf;
      int s = pdm_predict(f, &conf);
      printf("%d %.4f\n", s, conf);
    }
  } else if (!strcmp(argv[1], "health")) {
    float v, l, flt, h, s;
    while (scanf("%f %f %f", &v, &l, &flt) == 3) {
      pdm_health(v, l, flt, &h, &s);
      printf("%.6f %.6f %s\n", h, s, pdm_level(h));
    }
  } else if (!strcmp(argv[1], "simulate") && argc == 7) {
    int state = atoi(argv[2]), count = atoi(argv[6]);
    pdm_rng r;
    pdm_seed(&r, (uint32_t)atoi(argv[5]));
    for (int n = 0; n < count; n++) {
      pdm_simulate(state, (float)atof(argv[3]), (float)atof(argv[4]), &r, vib, cur);
      pdm_features(vib, cur, f);
      float conf;
      int s = pdm_predict(f, &conf);
      for (int i = 0; i < PDM_N_FEATURES; i++) printf("%.9g ", f[i]);
      printf("%d\n", s);
    }
  } else {
    return 2;
  }
  return 0;
}
