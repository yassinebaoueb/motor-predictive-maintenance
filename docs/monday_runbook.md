# Hardware day runbook (real rig)

The whole hardware run in one day, in order. Each step says **pass if** and **stop if**: do not go on to the
next step while one fails. Unplug USB and the 12 V adapter before you move any wire.

Already tested on USB only (20 Dec): ESP32 + USB cable, MPU6050 (pins not soldered yet), 3 LEDs with 1 kOhm,
buzzer module (MH-FMD, passive: sounds with tone(), pin idles HIGH).

## 0. Shop list (to show the seller)

1. Échanger le multimètre (il ne marche pas).
2. « Vous pouvez me souder les pins du MPU6050 ? »
3. 2 boutons poussoirs 6×6 mm, 4 pattes traversantes (pour breadboard).
4. Câble jack DC femelle à bornier (pour l'adaptateur 12 V).
5. Optionnel : une petite hélice 2 mm.

## 1. Before the shop (PC, 5 min, once)

Python runs in WSL, so WSL needs the ESP32's USB port. In **PowerShell as administrator**:

```
winget install usbipd
```

Pass if `usbipd list` shows "Silicon Labs CP210x USB to UART Bridge (COM3)" with a BUSID like `1-4`.

## 2. Multimeter checks, nothing connected to the ESP32

Set the multimeter to **V DC (20 V range)**: black probe COM, red probe V.

| Measure | Pass if | Stop if |
| --- | --- | --- |
| 12 V adapter through the DC jack terminal: red on +, black on - | 11.5 to 13 V | negative number: the + and - are swapped, swap the wires in the terminal |

## 3. Shared power rows on the breadboard

The ESP32 has only one 3V3 pin and two GND pins, but many parts need them. So we make two "shared rows"
(rails) on the **right side, lower half** (rows 31 to 60, the rails are cut in the middle):

- **blue (-) rail = GND**: jumper from the ESP32 **GND** (top side, next to 3V3) into this rail.
- **red (+) rail = 3V3**: jumper from the ESP32 **3V3** into this rail.

⚠️ Never put 5 V (VIN) or 12 V on this red rail: 3V3 parts would be damaged.

Every "GND" and "3V3" below means a hole of these rails.

## 4. Low-voltage parts (USB only, no 12 V)

| Part | Pin | Goes to |
| --- | --- | --- |
| MPU6050 (soldered) | VCC / GND / SCL / SDA | 3V3 rail / GND rail / D22 / D21 |
| LEDs | green / yellow / red, through 1 kOhm, short leg to GND | D26 / D27 / D33 |
| Buzzer | VCC / GND / I/O | **3V3 rail** (not VIN, see wiring.md) / GND rail / D32 |
| RESET button | 2 diagonal legs | D13 / GND rail |
| ACK button | 2 diagonal legs | D4 / GND rail |
| ACS712 | VCC / GND | **VIN** (bottom side, next to USB) / GND rail |
| ACS712 divider | OUT -> 10 kOhm -> middle row; middle row -> 20 kOhm -> GND rail | middle row -> **D35** |

Resistor colours (5 bands): 10 kOhm = brown-black-black-red-brown, 20 kOhm = red-black-black-red-brown.
The **20 kOhm goes to GND**.

**Multimeter check (USB plugged, motor not connected):** red probe on the divider middle row, black on GND.
Pass if **1.5 to 1.8 V** (the ACS712's 2.5 V zero x 2/3). Stop if above 3.3 V: unplug, the resistors are
swapped.

## 5. Mount the sensor

Screw the MPU6050 **flat** on the same plate as the motor, close to it, with the motor shaft horizontal.
The firmware reads the **Z axis** (perpendicular to the board). No glue or tape: it damps the vibration.

## 6. Motor power (12 V)

| From | To |
| --- | --- |
| DC jack **+** | ACS712 screw terminal **IP+** |
| ACS712 **IP-** | L298N **+12V** |
| DC jack **-** | L298N **GND** |
| L298N **GND** | ESP32 GND rail (**common ground**: without it the PWM signal means nothing) |
| L298N **ENA** (remove its jumper) | D25 |
| L298N **IN1 / IN2** | 3V3 rail / GND rail |
| L298N **OUT1 / OUT2** | the 2 motor wires |

⚠️ Do not connect the L298N **5V** pin to anything (the ESP32 gets its power from USB).
⚠️ 12 V never touches an ESP32 pin.

Check twice, then a photo before plugging the 12 V adapter.

## 7. Flash the real-rig firmware

In `firmware/esp32_pdm/esp32_pdm.ino` change 2 lines:

```
#define SIMULATE 0
#define STREAM 1
```

Upload (→ arrow). Pass if upload ends with "Hard resetting". The Serial Monitor now shows unreadable
characters: normal, the stream runs at 921,600 baud for Python. **Close the Arduino IDE** (it holds COM3).

## 8. Connect WSL to the board

PowerShell as administrator (the BUSID comes from `usbipd list`):

```
usbipd bind --busid 1-4
usbipd attach --wsl --busid 1-4
```

Then in WSL, in the repo with the venv active:

```
python -m pdm.rig_stream monitor --port /dev/ttyUSB0
```

Pass if one line per second, with `I ... A` and `... rpm` that change when the motor runs.
To flash again later: `usbipd detach --busid 1-4` first, then open the Arduino IDE.

## 9. Calibrate (healthy motor, running)

1. **Nominal current:** read `I ... A` in the monitor with the healthy motor at full speed. Put that value
   in `NOMINAL_CURRENT` in `esp32_pdm.ino` **and** in `src/pdm/rig_monitor.py`.
2. **Ripples per revolution:**
   ```
   python -m pdm.rig_stream calibrate --port /dev/ttyUSB0
   ```
   Let it run 30 s, then Ctrl+C. Put the number it prints in `COMMUTATOR_SEGMENTS` (src/pdm/rig.py) and
   `PDM_COMMUTATOR_SEGMENTS` (firmware/esp32_pdm/pdm_core.h).
3. Run the tests (`pytest -q`), re-flash (step 7, with `usbipd detach` first), re-attach (step 8).

## 10. Record the 6 states (about 45 min)

Keep the simulated model's scores first (for the report's "before / after"):

```
cp models/rig_metrics.json models/rig_metrics_simulated.json
```

Then one command walks you through all 6 states (it tells you how to set up each fault and waits for Enter):

```
python -m pdm.rig_stream session --port /dev/ttyUSB0 --seconds 300
```

Pass if it says `saved ~290 windows` after each state. A STOP during a recording is fine: stopped windows
are not saved; press RESET and let it run.

## 11. Retrain on your motor and put the new model on the board

```
python -m pdm.rig_models --real data/rig/real
python -m pdm.export_c
pytest -q
```

Write down what `rig_models` prints: test macro F1 of the tree and of the forest, the "before" score
(simulation-trained tree on your real data) and the confusion matrix. They go in the report.
Re-flash (step 7) with the new `model.h`.

## 12. Live check and film

For each fault: set it up, watch the board (LEDs, buzzer, motor slows down), the dashboard
(`streamlit run dashboard/app.py`, Motor rig tab -> ESP32), and Telegram. Then film the demo with the shot
list and take photos for the README.

## 13. Save the work (you run git)

```
git switch -c hardware/real-rig
git add data/rig/real models/rig_metrics.json models/rig_metrics_simulated.json firmware src
git commit -m "Real rig: calibration, recordings of the 6 states, tree retrained on the real motor"
git push -u origin hardware/real-rig
```
