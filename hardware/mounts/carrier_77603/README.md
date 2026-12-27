# carrier_77603: computer-box carrier inset

PROTOTYPE - FIT / LOAD / ELECTRICAL VALIDATION REQUIRED. The checks here are geometric. Nothing has
been printed or fitted.

One print-in-place job that prints flat and folds up into the carrier for everything inside the
computer box. It replaces the earlier `control_77603` chassis, tower rack, tower cap, strap bays,
harness clamp, INA3221 cradle and SMA clip (7 designs, 12 prints) with one print.

Owner, 2026-11-21: "redesign the carrier inset ... Make it simple, print in place, and easy to
install all the hardware to using riser screw mounts."

Source: `carrier_inset.scad` (OpenSCAD, mm, PETG). Checks: `python3 probe_carrier.py`.

## What it is

Four flat plates joined by printed cone-pin hinges:

- **Base**: sits on the box's four floor bosses and carries the board stack and two posts.
- **Back panel** (-Y): hinged to the base.
- **Two wings** (+X, -X): hinged to the back panel's side edges. The +X wing carries the shelf
  for the three SMA jacks.

It prints lying flat (387 x 258 x 141 mm) with every riser pointing up, so every board is screwed
on from above while the carrier lies on the bench. Then it folds into shape and eight M3 screws
lock it. Hinges and screws only: no latch, snap, ratchet or strap bar.

The box body, lid and antenna mounts are unchanged. The board stack, the three SMA jacks and the
four box-bolt nut collars are exactly where `control_77603` had them, so the lid, the RF cables
already specified and the Ethernet patch are unaffected.

## Inventory and where each item mounts

| Item | Qty | Where | Mount |
|---|---|---|---|
| Libre Alta + Seeed HaLow HAT, Raspberry Pi 5 + Active Cooler, AI HAT+, LC29H GPS HAT, Heltec HaLow carrier (one stack on M2.5 kit standoffs) | 1 stack | base | four 16 mm risers, 58 x 49 pattern |
| HiLetgo 30 A relay module (K-PI, K-ALTA) | 2 | back panel | four fixed M2.5 risers each, 44.5 x 27.5 pattern |
| Battery-to-USB-C converter (Pi) | 1 | +X wing, low | slotted-rail pad |
| Battery-to-USB-C converter (Alta) | 1 | -X wing, low | slotted-rail pad |
| Steering converter (L, R) | 2 | -X wing, high | slotted-rail pad each |
| INA3221 power monitor | 1 | -X wing, middle | four fixed M2.5 risers, 33.27 x 17.78 pattern (Adafruit #6062) |
| PCA9685 (Pi, Alta) | 2 | +X wing, high | four fixed M2.5 risers each |
| Pololu #2806 servo multiplexer | 1 | +X wing, high | two fixed M2 risers + two corner rests |
| SMA service jacks (Pi HaLow, GNSS, Alta HaLow) | 3 | shelf on the +X wing | D-flat holes, named PI / GNSS / ALTA |
| Automotive relay harness | 1 | back panel, low | cable-tie slots |

**Slotted-rail pads** remain only for the four converters, whose make and model are not on record (no hole pattern can be looked up without one). Each pad is
two long slotted rails and a slotted crossbar; an M2.5 standoff or screw forms its thread anywhere
along a slot.

- A brick with a mounting ear at each end: two screws on one long rail.
- A board with four corner holes: two screws on a long rail, one on the crossbar. That is three
  screws; the fourth corner hangs free. Put boards on kit standoffs so their solder tails clear the
  rails.
- A brick with no holes cannot be screwed down. Tie it through the belt loops under the long rails.

## Print order

1. `carrier_coupon.stl` (2 bodies, about 1 h): one hinge with its stop and lock block, a board
   riser, an M2 riser, a stack riser, a slotted rail and a nut collar. Free the hinge, fold the flap,
   drive the M3 lock screw and try each pilot with its screw before committing to the big print.
2. `carrier_fit_plate.stl` (about 20 min): lay the Pi / Alta, a PCA9685, the Pololu, a relay and the INA3221 on
   their outlines and look through the holes.
3. `carrier_inset_print.stl`: the carrier, one job, four bodies.

PETG, 0.4 mm nozzle, 0.2 mm layers, no supports. The two posts print 137 mm tall: print slowly.

## Assembly

1. Free the hinges: let the print cool, then rock each panel 10-20 degrees until it turns freely.
2. Press an M4 nut into each of the four collars on the base.
3. With the carrier flat, screw every board and module onto its risers or rails. Build the board
   stack on its kit standoffs, bottom set threaded male-end down through the Alta into the risers.
4. Fold both wings up against the back panel, then fold the back panel up against the base. This
   order matters: the jack shelf comes down onto the two posts.
5. Lock it with eight M3 x 10 screws: two through each wing into the base blocks, one through each
   wing into the back panel's corner block, two down through the shelf into the post tops.
6. Fit the three SMA jacks in the shelf (PI, GNSS, ALTA) from below; washer and nut on top.
7. Lower the carrier into the box and push the four M4 x 35 bolts up from under the arm layer.

To unfold for service, take the jacks off the shelf first: their leads are short.

## Screws

| Screw | Qty | Use |
|---|---|---|
| M3 x 10 pan head | 8 | fold locks |
| M2.5 x 6 + kit standoffs | about 30 | boards and pads |
| M2 x 6 | 2 | Pololu |
| M4 x 35 + plain nut | 4 | box bolts (existing) |

## Measure before printing: these are assumptions, not data

1. **The four converters:** size and hole pattern unknown. Pad capacities: USB-C Pi 36 x 55,
   USB-C Alta 40 x 55, steering L and R 45 x 41, each 26.5 mm tall.
2. **The relays:** 72 x 40 x 24 with four 3.1 mm holes on 44.5 x 27.5, from vendor listings for this board type, not from the owner's boards. Where the pattern sits on the board is not published: it is assumed centred. Check on the fit plate.
3. **The INA3221 module:** assumed to be Adafruit #6062 (38.35 x 22.86, holes 2.54 in from each corner). The purple 38.6 x 31.6 module has no published hole spacing and would need new risers. Check on the fit plate.
4. **PCA9685 clones:** pattern taken from Adafruit #815 (55.9 x 19.05). Check on the fit plate.
5. **Stack height:** every spacing is an estimate; 2.5 mm is spare under the shelf.
6. **Pilots:** 2.2 mm for M2.5, 1.7 mm for M2, 2.5 mm for M3 and the 2.1 mm rail slot are design
   values. Try them on the coupon.

Give me any of these sizes and the pad becomes fixed risers at the real pattern.

## RF cables (carried over unchanged from control_77603, commit 15da837)

The stack and the three jacks have not moved, so the cable list is the one already specified. The routes were modelled against the old tower; they are no longer checked by a test.

Purchase list (RF):

| Cable | Connectors | Cable | Route (closed) | Rule | Buy |
|---|---|---|---|---|---|
| Pi tower lead | U.FL (IPEX MHF I) plug -> SMA-F D-flat bulkhead | 1.13 mm | 36 mm | + 20 | Taoglas CAB.011, 95 mm |
| GNSS tower lead | U.FL plug -> SMA-F bulkhead | 1.13 mm | 61 mm | + 20 | kit cable ~170 mm (conditions above) |
| Alta tower lead | U.FL plug -> SMA-F D-flat bulkhead | 1.13 mm | 181 mm | + 20 | 250 mm |
| Pi lid pigtail | N-F bulkhead -> SMA-M right-angle plug | 1.13 mm | 105 mm | + 100 | 250 mm |
| Alta lid pigtail | N-F bulkhead -> SMA-M right-angle plug | 1.13 mm | 162 mm | + 100 | 300 mm |
| GNSS lid jumper | SMA-F D-flat bulkhead (panel >= 3.0 mm) -> SMA-M right-angle plug | 1.13 mm | 41 mm | + 100 | 150 mm |

Sources: SMA bulkhead data Taoglas CAB.011 p.7 / Linx CSH-SGFB / MIL-STD-348A; right-angle plug

## Pictures and wiring

`probe_carrier.py` renders the carrier with pictures of the hardware on it (rough coloured shapes,
not dimensional data; the converters are assumed black bricks):

- `prev_carrier_flat_loaded.png` (top view) and `_front_right`, `_front_left`, `_back_right`, `_back_left`;
- `prev_carrier_folded_loaded.png` and `_front`, `_back`, `_left`, `_right`, `_top`, `_front_left`,
  `_back_right`, `_back_left`;
- `prev_carrier_folding.png` (part-way through the fold) and `prev_carrier_in_box.png`.

`python3 wiring_overlay.py` draws the wiring over the flat top view, one cable per labelled line:
`prev_carrier_flat_loaded_wiring.png` (everything) and one sheet per group,
`prev_carrier_wiring_power.png`, `_i2c`, `_servo`, `_relays`, `_data` and `_antenna`.

`python3 wiring_3d.py` builds the 3D wiring model of the folded carrier (`wiring_model.scad`,
with the conductor list it writes to `wires_generated.scad`):

- `prev_carrier_wiring_3d_open_side_right.png`, `_open_side_left`, `_back_right`, `_back_left`,
  `_top`, `_open_side`: all 48 conductors, pin to pin, each with a flag carrying its code;
- `prev_carrier_wiring_3d_power.png`, `_i2c`, `_servo`, `_relays`, `_data`, `_antenna`: one group each;
- `prev_carrier_wiring_3d_legend.png`: every conductor, from which pin to which pin, what it is
  for and whether it is ready, to check first, or not decided;
- `carrier_wired.glb`: the same model as a coloured 3D file (carrier, hardware, pins and one layer
  per wire group) for any GLB viewer; it has no flags.

All of it is a schematic from `docs/2026-10-30-dual-controller-electrical-model.md`, the owner's
rulings (`plan/2026-11-22-alignment/00-decisions.md`) and the configs, not a tested harness.
`tests/unit/test_carrier_wiring.py` compares the Pi's header pins and the servo channels in the
drawings with `config/tractor.yaml` and `spec/hardware.yaml`.

- pin positions on the 40-pin headers are the standard ones; on the PCA9685, Pololu, relay and
  INA3221 boards they are approximate, drawn from the usual layouts and not measured;
- the routes are tidy straight runs, not dressed cable paths;
- a red ball on a wire's end marks a pin or supply that no document decides;
- Pi signals are assumed to be picked up on the top board's pass-through header, and Alta signals
  on its HaLow HAT's header. Whether those headers pass every pin through is not established.

What to watch for when wiring from them:

- **The Pi's servo board is on the software I2C bus 3:** SDA on header pin 15 (GPIO22), SCL on pin
  16 (GPIO23), never pins 3 and 5 (GPIO3 is the HaLow card's WAKE line). The Pi has no pull-ups
  there, and SDA and SCL have not been measured at idle yet, so these wires read "check first".
- **The throttle servo's signal is channel 1 of the Pi's PCA9685** (ruling R6). The carrier prints
  "THROTTLE" under the Alta's PCA9685 (`carrier_inset.scad`); that label is out of date.
- **The Pi drives its relay K-PI from pin 37** (GPIO26, ruling R23); the trigger level is still to
  be measured. The two contacts in series can only permit the blade, not engage it (conflict C1), and
  the engaging contact of ruling R5 is not designed. No relay is allocated for the engine kill
  (GPIO20, pin 38), so no wire is drawn to it.
- **5 V for the relays, the multiplexer and the throttle servo comes from a controller's header**
  (ruling R21); which controller, and which pin, is not decided.
- **In the views from above, the Alta's I2C wires (I3) rise past the Pi header's pins 3 and 5**
  from the board below. They do not touch the Pi.

## Checks (`python3 probe_carrier.py`)

- **Mesh and print-in-place gate** (`../check_mesh.py`) on all three prints: closed solids, bed
  contact, printer volume, gaps of at least 0.35 mm, no overhang over another body.
- **Island check:** no layer region starts in mid-air.
- **Fold sweep**, in assembly order and carrying every board: no solid enters another, and the
  hinge zones keep 0.48 mm until the stops close.
- **CSG probes on the folded carrier:** clear of the real box body, the closed lid, the antenna
  keep-outs, the glands, breather, camera port, box bolts and cable zones; boards clear of the
  carrier and of each other; stops, shelf and boss seats in contact.
- `--set name=value` overrides one value to prove a check can fail, for example
  `--set stk_top=170` (the stack through the shelf) fails two checks.

## Limits

- Not physically validated. Strength, vibration and heat are not checked.
- A slot holds a screw by two walls, not a full hole: trial it on the coupon.
- The RJ45 / USB plug room is 36 mm, 1.5 mm less than before, because the wings stand 3 mm off the
  walls for the lock-screw heads.
- Folding happens outside the box. Hinge play is 0.7 mm; the lock screws take it out.
