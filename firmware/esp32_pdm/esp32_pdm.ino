/* Motor predictive maintenance on an ESP32: edge AI, no PC needed.
 *
 * Every second: read 1 s of vibration + current -> 13 features (RMS, crest, kurtosis, FFT bands...)
 * -> Decision Tree (model.h, exported from Python) -> fuzzy health % and speed % -> PWM speed command,
 * status LEDs, a buzzer alarm for the workers on site, and a one-line report on the serial monitor.
 * (The machine owner, off site, gets a Telegram message from the PC: src/pdm/alerts.py + n8n.)
 *
 * SIMULATE 1 (default, for Wokwi): the signals come from the built-in motor simulator.
 *   - button "FAULT" cycles the simulated state: normal, imbalance, misalignment, looseness, friction, overload
 *   - potentiometer "SEVERITY" sets how strong the fault is
 *   - the PWM speed command feeds back into the simulated motor: slowing down really lowers an
 *     imbalance (its force grows with speed squared)
 * SIMULATE 0: real MPU6050 (I2C) + ACS712 current sensor, see docs/wiring.md.
 * STREAM 1: after each window, also send one "PDM {...}" line with the decision and the raw samples
 *   (921,600 baud) for the PC: live dashboard, recording real data to retrain the tree
 *   (src/pdm/rig_stream.py). The PC can send "R" (= RESET button), "F" (= FAULT button) and "A" (= ACK).
 *
 * After a STOP the motor stays stopped until the "RESET" button is pressed (maintenance done; in
 * simulation this also clears the simulated fault). The "ACK" button silences the buzzer (a worker is on
 * it); the LEDs stay on, and the owner's Telegram is told the alarm was acknowledged.
 */
#include <Wire.h>

#include "model.h"
#include "pdm_core.h"

#define SIMULATE 1
#define STREAM 0
// CONTROL 1: the AI drives the motor (slow down, STOP) and the buzzer. CONTROL 0 = recording mode on the
// real rig: the motor stays at full speed whatever the (not yet retrained) model says, the buzzer stays
// silent, and the LEDs and the serial report still show the prediction.
#define CONTROL 1
#define BAUD (STREAM ? 921600 : 115200)

const int PIN_MOTOR = 25;     // PWM to the motor driver (an LED in Wokwi: brightness = speed)
const int PIN_GREEN = 26;     // healthy
const int PIN_YELLOW = 27;    // warning
const int PIN_RED = 33;       // critical
const int PIN_FAULT_BTN = 14; // cycle the simulated fault
const int PIN_RESET_BTN = 13; // restart after a stop
const int PIN_SEVERITY = 34;  // potentiometer (ADC)
const int PIN_CURRENT = 35;   // ACS712 output through a 5 V -> 3.3 V divider (ADC)
const int PIN_BUZZER = 32;    // buzzer module: the alarm for the workers next to the machine
const int PIN_ACK_BTN = 4;    // ACK: a worker silences the alarm ("we are on it"); the LEDs stay on
const int BUZZER_HZ = 2700;   // loudest tone of a small piezo (passive buzzer only)
// Our MH-FMD module is PASSIVE (tested 20 Dec: it beeps with tone(), not with a plain LOW), like the
// Wokwi buzzer, so the alarm is a 2.7 kHz square wave. Set to 1 for an active module that beeps by itself.
#define BUZZER_ACTIVE 0
// The module is "low-level trigger" (printed on it): its transistor conducts on LOW, so the pin idles
// HIGH between tones (no current through the buzzer). Set to 0 for a module triggered by HIGH.
#define BUZZER_ACTIVE_LOW 1
#define BUZZER_ON (BUZZER_ACTIVE_LOW ? LOW : HIGH)
#define BUZZER_OFF (BUZZER_ACTIVE_LOW ? HIGH : LOW)
#define BUZZER_SILENT_DUTY (BUZZER_ACTIVE_LOW ? 255 : 0) // 8-bit PWM: 255 = always HIGH, 0 = always LOW

const float NOMINAL_CURRENT = 1.2f; // A, healthy load current (calibrate on the real motor)
const int HOLD_WINDOWS = 10;        // after a warning, stay slowed down at least 10 s before speeding up
const uint8_t MPU_ADDR = 0x68;

static float vib[PDM_N], cur[PDM_N];
static pdm_rng rng;
static int sim_state = S_NORMAL;
static float speed_cmd = 100.0f; // %
static bool stopped = false;
static int hold = 0; // windows left before the motor may speed up again
static uint32_t window_count = 0;
static volatile int alarm_level = 0;      // 0 healthy, 1 warning, 2 critical (read by the alarm task)
static volatile uint32_t alarm_since = 0; // millis() when that level started
static volatile bool alarm_acked = false; // a worker pressed ACK: buzzer silent until the level changes
static volatile bool ack_event = false;   // tells the loop to print the ACK
#if STREAM
static char stream_buf[PDM_STREAM_MAX];
#endif
#if !SIMULATE
static float cur_zero_v = 2.5f; // ACS712 output at 0 A, measured at boot with the motor off
#endif

static bool pressed(int pin, bool &was_down) { // falling-edge detection, buttons wired to GND
  bool down = digitalRead(pin) == LOW;
  bool edge = down && !was_down;
  was_down = down;
  return edge;
}

#if !SIMULATE
static void mpu_begin() {
  Wire.begin(21, 22, 400000);
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x6B); Wire.write(0); Wire.endTransmission();   // wake up
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1C); Wire.write(0x08); Wire.endTransmission(); // +-4 g: the real rig shakes ~1-1.5 g RMS
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1A); Wire.write(1); Wire.endTransmission();   // DLPF 184 Hz
}

static float mpu_read_z_g() {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x3F); Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)2);
  int16_t raw = (Wire.read() << 8) | Wire.read();
  return raw / 8192.0f; // LSB per g at +-4 g
}

static void read_window() { // 1,024 samples at 1,024 Hz
  const uint32_t period_us = 1000000UL / PDM_FS;
  uint32_t next = micros();
  for (int i = 0; i < PDM_N; i++) {
    while ((int32_t)(micros() - next) < 0) {}
    next += period_us;
    vib[i] = mpu_read_z_g();
    float volts = analogReadMilliVolts(PIN_CURRENT) / 1000.0f * (5.0f / 3.3f); // undo the divider
    cur[i] = (volts - cur_zero_v) / 0.185f;                                     // ACS712-05B: 185 mV/A
  }
  float m = 0; // the accelerometer also sees gravity: remove the mean (AC coupling)
  for (int i = 0; i < PDM_N; i++) m += vib[i];
  m /= PDM_N;
  for (int i = 0; i < PDM_N; i++) vib[i] -= m;
}

static void calibrate_current_zero() { // motor off: whatever the sensor reads now is 0 A
  analogWrite(PIN_MOTOR, 0);
  delay(500);
  float sum = 0;
  for (int i = 0; i < 1000; i++) {
    sum += analogReadMilliVolts(PIN_CURRENT) / 1000.0f * (5.0f / 3.3f);
    delayMicroseconds(500);
  }
  cur_zero_v = sum / 1000;
}
#endif

static void set_leds(const char *level) {
  digitalWrite(PIN_GREEN, level[0] == 'h');
  digitalWrite(PIN_YELLOW, level[0] == 'w');
  digitalWrite(PIN_RED, level[0] == 'c');
  int code = pdm_level_code(level);
  if (code != alarm_level) { // a new level restarts its alarm pattern
    alarm_since = millis();
    alarm_level = code;
    alarm_acked = false; // a new level needs a new ACK
  }
}

// The loop is busy reading a 1 s window, so the buzzer pattern and the ACK button run in their own
// FreeRTOS task: the alarm stops the moment a worker presses ACK.
static void alarm_task(void *) {
  bool on = false, ack_down = false;
  for (;;) {
    if (pressed(PIN_ACK_BTN, ack_down) && alarm_level > 0 && !alarm_acked) {
      alarm_acked = true;
      ack_event = true;
    }
    bool want = CONTROL && !alarm_acked && pdm_alarm(alarm_level, millis() - alarm_since);
    if (want != on) {
#if BUZZER_ACTIVE
      digitalWrite(PIN_BUZZER, want ? BUZZER_ON : BUZZER_OFF);
#else
      // A square wave at BUZZER_HZ to beep, a constant level (0 % or 100 % duty) for silence. No
      // tone()/noTone(): on core 3.x noTone() detaches the pin from its own task, and our pinMode()
      // right after it freed the same LEDC bus twice ("CORRUPT HEAP" reboot on the real rig, 21 Dec).
      ledcWrite(PIN_BUZZER, want ? 128 : BUZZER_SILENT_DUTY);
#endif
      on = want;
    }
    vTaskDelay(pdMS_TO_TICKS(25));
  }
}

void setup() {
  Serial.begin(BAUD);
  pinMode(PIN_MOTOR, OUTPUT);
  pinMode(PIN_GREEN, OUTPUT);
  pinMode(PIN_YELLOW, OUTPUT);
  pinMode(PIN_RED, OUTPUT);
  pinMode(PIN_FAULT_BTN, INPUT_PULLUP);
  pinMode(PIN_RESET_BTN, INPUT_PULLUP);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, BUZZER_OFF); // idle HIGH: a low-trigger module stays off from boot
#if !BUZZER_ACTIVE
  ledcAttach(PIN_BUZZER, BUZZER_HZ, 8); // once, here: the alarm task then only changes the duty
  ledcWrite(PIN_BUZZER, BUZZER_SILENT_DUTY);
#endif
  pinMode(PIN_ACK_BTN, INPUT_PULLUP);
  xTaskCreate(alarm_task, "alarm", 4096, nullptr, 1, nullptr);
  pdm_seed(&rng, 12345);
#if !SIMULATE
  analogWriteFrequency(PIN_MOTOR, 20000); // 20 kHz PWM: silent, and far above the 512 Hz we analyse
  mpu_begin();
  calibrate_current_zero();
#endif
  Serial.println("Motor monitor ready. FAULT button = next simulated fault, RESET = restart after stop, ACK = silence the alarm.");
}

void loop() {
  static bool fault_down = false, reset_down = false;
  uint32_t start = millis();

  char command = 0; // the PC can press the buttons too (dashboard RESET)
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == 'R' || c == 'F') command = c;
    if (c == 'A' && alarm_level > 0 && !alarm_acked) { // the dashboard's ACK button
      alarm_acked = true;
      ack_event = true;
    }
  }
  if (ack_event) {
    ack_event = false;
    Serial.println(">>> ACK: a worker silenced the alarm (LEDs stay on until the fault is gone)");
  }

  if (pressed(PIN_FAULT_BTN, fault_down) || command == 'F') {
    sim_state = (sim_state + 1) % PDM_N_STATES;
    Serial.printf(">>> simulated state is now: %s\n", PDM_STATE_NAMES[sim_state]);
  }
  if ((pressed(PIN_RESET_BTN, reset_down) || command == 'R') && stopped) {
    stopped = false;
    speed_cmd = 100.0f;
#if SIMULATE
    sim_state = S_NORMAL; // the maintenance fixed the simulated fault
#endif
    hold = 0;
    Serial.println(">>> RESET: maintenance done, motor restarted");
  }

  if (stopped) { // keep measuring the stopped motor (the PC sees it), but no diagnosis
    analogWrite(PIN_MOTOR, 0);
    set_leds("critical");
#if SIMULATE
    pdm_simulate_stopped(&rng, vib, cur);
#else
    read_window();
#endif
    window_count++;
    Serial.println("STOPPED: fix the fault, then press RESET");
#if STREAM
    Serial.write(stream_buf, pdm_stream_line(stream_buf, sizeof stream_buf, window_count, -1, 0, 0, 0, 1, alarm_acked, vib, cur));
#endif
    uint32_t used = millis() - start;
    if (used < 1000) delay(1000 - used);
    return;
  }

#if SIMULATE
  float severity = 0.3f + 0.7f * analogRead(PIN_SEVERITY) / 4095.0f;
  pdm_simulate(sim_state, severity, speed_cmd / 100.0f, &rng, vib, cur);
#else
  read_window();
#endif

  float f[PDM_N_FEATURES], confidence, health, speed;
  pdm_features(vib, cur, f);
  int state = pdm_predict(f, &confidence);
  float fault = state == S_NORMAL ? 0.0f : confidence;
  pdm_health(f[F_VIB_RMS], f[F_CUR_MEAN] / NOMINAL_CURRENT, fault, &health, &speed);
  const char *level = pdm_level(health);

  if (!CONTROL) {
    speed_cmd = 100.0f; // recording: constant full speed, never stop
  } else if (speed < 20.0f) { // the fuzzy controller asks to stop: latch until RESET
    stopped = true;
    speed_cmd = 0.0f;
  } else {
    // Slowing down hides a fault (an imbalance shakes less at low speed), so after a warning the
    // motor is not allowed to speed up again for HOLD_WINDOWS seconds: no fast/slow oscillation.
    if (level[0] != 'h' || state != S_NORMAL) hold = HOLD_WINDOWS;
    else if (hold > 0) hold--;
    if (hold > 0 && speed > speed_cmd) speed = speed_cmd;
    speed_cmd = 0.5f * speed_cmd + 0.5f * speed; // smooth the command: no jerks on the motor
  }
  analogWrite(PIN_MOTOR, (int)(speed_cmd * 2.55f));
  set_leds(level);

  window_count++;
#if SIMULATE
  Serial.printf("[%4lus] sim %-12s sev %.2f | ", (unsigned long)window_count, PDM_STATE_NAMES[sim_state], severity);
#else
  Serial.printf("[%4lus] ", (unsigned long)window_count);
#endif
  Serial.printf("pred %-12s %3.0f%% | vib %.3f g  I %.2f A  %4.0f rpm | health %3.0f%% %-8s | speed %3.0f%%%s | %s\n",
                PDM_STATE_NAMES[state], confidence * 100, f[F_VIB_RMS], f[F_CUR_MEAN], f[F_SPEED_RPM],
                health, level, speed_cmd, stopped ? " STOP" : "", PDM_ACTIONS[state]);
#if STREAM
  Serial.write(stream_buf, pdm_stream_line(stream_buf, sizeof stream_buf, window_count, state, confidence, health,
                                           speed_cmd, stopped, alarm_acked, vib, cur));
#endif

  uint32_t used = millis() - start;
  if (SIMULATE && used < 1000) delay(1000 - used); // real mode: reading the window already takes 1 s
}
