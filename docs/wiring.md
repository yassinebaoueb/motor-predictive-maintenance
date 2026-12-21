# Wiring

The board is an **ESP32 DevKit** (the Arduino Uno has 2 KB of RAM: too small for a 1,024-sample FFT).
The same circuit runs in the Wokwi simulator: [firmware/esp32_pdm/diagram.json](../firmware/esp32_pdm/diagram.json).

| Module | Pin | ESP32 |
| --- | --- | --- |
| MPU6050 (GY-521) | VCC / GND | 3V3 / GND |
| | SDA / SCL | GPIO 21 / GPIO 22 |
| ACS712 5A | VCC / GND | 5V / GND |
| | OUT | GPIO 35 through a divider (10 kOhm to OUT, 20 kOhm to GND): the ESP32 ADC takes at most 3.3 V |
| | IP+ / IP- | in series between the 12 V supply (+) and the L298N +12V input |
| L298N | ENA | GPIO 25 (PWM), remove the ENA jumper |
| | IN1 / IN2 | 3V3 / GND (one direction is enough) |
| | +12V / GND | 12 V adapter; GND also to ESP32 GND (common ground) |
| | OUT1 / OUT2 | DC motor |
| Severity potentiometer (simulation only) | SIG | GPIO 34 |
| FAULT button (simulation only) | one side / other side | GPIO 14 / GND |
| RESET button | one side / other side | GPIO 13 / GND |
| ACK button (a worker silences the alarm) | one side / other side | GPIO 4 / GND |
| LEDs + 220 Ohm to 1 kOhm (1 kOhm is dimmer but fine) | green / yellow / red | GPIO 26 / 27 / 33 |
| Passive buzzer module MH-FMD, low-level trigger (alarm for the workers, driven with `tone()`; an active module works with `BUZZER_ACTIVE 1`) | VCC / GND / I/O | 3V3 / GND / GPIO 32 |

"5V" is the DevKit pin printed **VIN** (next to GND, at the USB end): with USB plugged in it gives about
5 V. Do not confuse it with **VN** (next to VP, at the other end), which is a sensor input.

The buzzer module is passive (tested: it sounds with `tone()`, not with a plain LOW) and switches with a
PNP transistor whose emitter is on VCC. Between tones the firmware holds the pin **HIGH** so the
transistor is off (`BUZZER_ACTIVE_LOW 1`). Power it from **3V3**, not 5 V: with VCC = 5 V the ESP32's
HIGH (3.3 V) is still 1.7 V below VCC, so the transistor never fully turns off and current keeps flowing
through the buzzer.

The 12 x 12 mm push buttons with flat (SMD) legs do not fit the breadboard: push two female jumper ends
onto two **diagonal** legs (opposite corners are always the two sides of the switch), or use 6 x 6 mm
through-hole buttons. No resistor is needed: the pins use the ESP32's internal pull-up (`INPUT_PULLUP`).

In Wokwi a white LED on GPIO 25 stands for the motor: its brightness is the PWM speed.

Signal quality on the real rig:
- **Current anti-aliasing:** put a low-pass filter between the divider and GPIO 35 (1 kOhm in series, then
  470 nF to GND, cut-off about 340 Hz). The ESP32 samples at 1,024 Hz, so anything above 512 Hz (PWM
  edges, brush noise) would fold back into the spectrum. The commutator ripple (about 150-200 Hz) passes.
- **PWM at 20 kHz** (set by the firmware): far above the analysed band and inaudible.
- **Current zero:** measured at boot with the motor off, so keep the motor still while the ESP32 starts.
- **Speed from the current:** run `python -m pdm.rig_stream calibrate` once to get your motor's ripples
  per revolution (see firmware/esp32_pdm/README.md).

Mounting: screw the MPU6050 firmly to the same plate as the motor, close to it.
Glue or tape will damp the vibration and hide faults.

Fault simulations on a real rig:
- **Imbalance:** coin or blu-tack on one side of the propeller/disc.
- **Misalignment:** shift the motor a few millimetres off the axis of what it drives.
- **Loose mount:** loosen the motor clamp screws, or put the motor on foam.
- **Friction:** press a piece of felt against the shaft or disc.
- **Overload:** add a heavier disc or hold the shaft lightly.
