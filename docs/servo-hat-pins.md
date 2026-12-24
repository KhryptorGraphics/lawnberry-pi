# Which pins carry the lever-servo signals

> The push-mower sections of this note (RoboHAT RP2040 drive controller, Cytron MDDRC10, their wiring
> and hazards) went with that hardware (owner decision D4) and its backend code. The mower is the
> Toro TimeCutter 77603 ([`tractor-platform.md`](tractor-platform.md)). Nothing here has been wired or
> measured on the mower.

The lever and throttle servos are driven by a PCA9685 board on the Pi 5, at I2C address **0x41**
(A0 jumper bridged) on **bus 3** (`/dev/i2c-3`), not by a HAT:

| Signal | On the Pi 5 | Notes |
|---|---|---|
| PCA9685 SDA | GPIO22, header pin 15 | software `i2c-gpio` bus ([`deployment-guide.md`](deployment-guide.md), "Software I2C bus") |
| PCA9685 SCL | GPIO23, header pin 16 | same |
| Left lever | PCA9685 channel 0 | through the Pololu #2806 servo multiplexer |
| Throttle | PCA9685 channel 1 | the Pi's board (owner ruling R6) |
| Right lever | PCA9685 channel 2 | through the multiplexer |
| Blade PTO relay | GPIO26, header pin 37 | no contact that engages the PTO is designed (conflict C1) |
| Engine-kill relay | GPIO20, header pin 38 | energise to run; nothing energises it yet |

- **Not header pins 3/5 (I2C1).** GPIO3 is the HaLow card's WAKE line and I2C1 is off on the Pi.
- **Not GPIO5** (header pin 29): the HaLow card's RESET line.
- There is no starter relay (owner ruling R4).
- Servo power (12 V) runs from its own converter to each servo, never through the PCA9685's `V+`
  terminal or the multiplexer. Only the PWM wire goes there; ground is common.

The values are `config/tractor.yaml` and `spec/hardware.yaml`;
`python3 scripts/check_hardware_pin_conflicts.py` compares them.
