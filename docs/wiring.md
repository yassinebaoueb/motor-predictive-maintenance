# Wiring

| Module | Pin | Arduino Uno |
| --- | --- | --- |
| MPU6050 (GY-521) | VCC / GND | 5V / GND |
| | SDA / SCL | A4 / A5 |
| ACS712 5A | VCC / GND | 5V / GND |
| | OUT | A0 |
| | IP+ / IP- | in series between the 12 V supply (+) and the L298N +12V input |
| L298N | ENA | D9 (PWM), remove the ENA jumper |
| | IN1 / IN2 | D7 / D8 |
| | +12V / GND | 12 V adapter; GND also to Arduino GND (common ground) |
| | OUT1 / OUT2 | DC motor |
| DS18B20 (optional) | DATA | D2 with a 4.7 kOhm pull-up to 5V |

Mounting: screw the MPU6050 firmly to the same plate as the motor, close to it.
Glue or tape will damp the vibration and hide faults.

Fault simulations:
- **Imbalance:** coin or blu-tack on one side of the propeller/disc.
- **Loose mount:** loosen the motor clamp screws, or put the motor on foam.
- **Friction:** press a piece of felt against the shaft or disc.
- **Overload:** add a heavier disc or hold the shaft lightly.
