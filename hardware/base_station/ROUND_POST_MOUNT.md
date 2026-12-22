# Round-pole mount: the base with the front jaw built in

Since 2026-12-21 the box and the front half of the pole clamp print as one piece: the round-pole
base carries the front jaw on its back wall. A separate rear jaw closes it round the pole, and two
identical keys slide down over tapered rails at the joint and draw the jaws together. The keys'
inner flanks and the rails form a matching 12.4° dovetail that blocks sideways pull-off; each key's
release pawl catches a toothed rack to block upward withdrawal. Nothing hangs in a saddle any more.

![The round-pole base on its pole, with the rear jaw and both keys](prev_base_station_round_mounted.png)

Measure the **outside circumference** at the installation height; do not use the nominal pipe
size. Print the base for your pole, the matching rear jaw, and **two**
[locking keys](round_post_mount_key_print.stl).

| Outside circumference | Nominal diameter | Base with the front jaw | Rear jaw |
|---|---:|---|---|
| 7.60 in | 61.45 mm | [STL](base_station_round_8in_print.stl) | [STL](round_post_mount_8in_rear_print.stl) |
| 10.925 in | 88.33 mm | [STL](base_station_round_11_5in_print.stl) | [STL](round_post_mount_11_5in_rear_print.stl) |

Filenames keep the original size labels (both circumferences are 5% below the original
estimates); choose by the measured circumference.

## 2026-12-21: one piece with the box

Owner: "redesign the basestation box so those are no two pieces that fit together, but one side
of the pole connection and the basestation box all prints as a single peice. The connection must
be very very strong." The previous front jaw broke where the saddle the box hung on joined the
collar, on two thin strips of floor beside the latch leaf's slot.

- **The jaw is part of the base.** It grows out of the flat-floor base's back wall, from the
  slab's underside (the print bed) to 1.5 mm under the lid's back skirt, and the rails stand
  straight out of it. At the wall it is 210.2 mm wide: it spans the back wall between the two
  end rear posts and merges into their bridges over their full 27 mm depth, one 261.2 mm block
  along the wall, on the bed. Right under the skirt its top steps down to clear the lid; the
  collar itself is the full 110 mm.
- **Three rear posts** (owner, later the same day: "move those antenna mounts further towards the
  edges and put one in the middle as well"): at x = −120.6, 0 and +120.6 mm, one at each end of
  the back wall's straight run and one in the middle, standing in the jaw. Every post and its
  bridge stands on the bed, and each shaft stays open at the bottom, the middle one through the
  jaw. They replaced the two posts at x = −72 and +81, which stood on feet tying the slab's back
  edge to a 126 mm jaw across 184.4 mm.
- **No hanger, no saddle.** The base has no hanger plate, and the slab has no saddle seats: it is
  solid in front of the jaw. Inside, the box is unchanged, so the insert with the boards and the
  lid fit as before. Later the same day the power box became 4 in wide and the base's right slot
  for it moved 48.4 mm inboard, so a power box printed before then does not fit this base
  ([README](README.md)).
- **Unchanged:** the rear jaw and the keys (both 2026-12-20), the pin, the insert and the mast.
  The lid lost its antenna port, whose antenna moved to the middle rear post
  ([README](README.md)).

Times the design load each section holds, 7.60 in pole (the 5 kg box and the mast, rated 16.5 N at
700 mm since its lower tube grew 3 in on 2026-12-21, with 100 N pushed down on the box):

| Section | Two pieces (2026-12-12, broke) | One piece (2026-12-21) |
|---|---:|---:|
| Saddle floor at the leaf slot's ends | 0.8 | no saddle |
| Saddle arms | 3.5 | no saddle |
| Jaw where it leaves the box's back wall | no jaw | over 500 |
| Slab and floor in line with the jaw and the end posts' bridges, nothing else counted | no jaw | 12.6 |
| Keys: side walls, across the print layers | 0.2 | 4.9 |
| Front jaw, where the rails meet it | 1.0 | 10.9 |
| Rails, where they leave the jaws | 2.3 | 10.9 |
| Rear jaw wall | 1.9 | 16.8 |

The keys, at 4.9 times, are now the weakest part between the box and the pole; the box
side of the joint holds 12.6 times even counting only the slab and floor in line with the jaw and
the end posts' bridges (the walls and the backing inside the back wall carry part of it too). The
10.925 in base gives the same joint figures. On that pole the box tips the clamp 4 % harder
(24.2 N m against 23.3), so the clamp holds a little less: keys 4.7, front jaw and rails 10.4,
rear jaw wall 16.0 times. These are calculations, not tests: assumed PETG strengths
(`mount_interface.scad`), solid plastic in those sections, and for the clamp an assumed split of
the load between the jaws and the keys (`round_post_mount.scad`, strength estimate;
`base_station_enclosure.scad`, round-pole jaw).

## Print

Outdoor-grade PETG, floor down as exported. As solid volume the 7.60 in base is 2675 cm³ (the
flat-floor base with the hanger is 1549) and the 10.925 in base 2872 cm³; the 7.60 in rear jaw is
225 cm³ and each key 65 cm³. Use at least five walls, and solid infill (a slicer modifier) over
the jaw, the end rear posts' bridges and the first 60 mm of floor in front of the back wall: the
figures above assume solid plastic there. Print the keys solid. Keep supports and brim out of the
racks, the rails and the pole seat. Check that both keys slide freely on the unloaded rails and
that the pawls flex and return without cracking.

## Mount

The box is the front jaw, so it goes on the pole first, empty: no insert, power box or mast yet.
Fit the five antenna jacks before it goes up ([README](README.md#assembly), step 2): the middle
rear post's shaft opens under the jaw, next to the pole.

1. Hold the base against the pole at the installation height, the jaw's seat on the pole and the
   box level. A helper, or a hose clamp round the pole just under the jaw as a lower stop, makes
   this easier.
2. Place the rear jaw on the far side of the pole. Start one key from the top of each rail pair.
   Turn the second key 180° so both pawls face their racks: one rack is on the box's jaw, the
   other on the rear jaw.
3. Press the keys down by hand, alternating sides, until both pawls engage and the box does not
   move on the pole. Make sure each key captures **both** rails. Pull up lightly on each key to
   check that it is latched. If the jaws slip with both keys seated, or the keys bind before they
   engage, take the box down. Do not hammer the keys in.
4. Then fit the insert with the boards, the power box and the mast ([README](README.md#assembly)).

To remove: take the mast, the power box and the insert out, support the box, pull each key's pawl
outward through the finger opening and slide the key up, then lift the rear jaw and the box away.

Ground-test the installed box and mast on the actual pole, including when wet. Check for downward
slip, rotation, creep and cracking. Use a positive lower stop and independent fall protection
where a fall could cause harm. The CAD checks verify geometry, not a safe working load. Before the
box goes up for good, load it on the pole at least as hard as the load that broke the previous
front jaw.

## Checks

`python3 probe_round_post_mount.py` rebuilds the rear jaws and the key and checks pole fit, lateral
key capture, wedge closure and release, and mesh integrity, with the front jaw as the base builds
it. Its build echoes the strength estimate (`ROUND clamp`) and fails if the keys drop below 3
times the design load or the rails and jaw walls below 2 times.

`python3 probe_base_station.py` builds both bases and checks them: closed solids, bed contact and
printer volume, no mid-air layer starts; the lid closes on its rim and opens clear of the jaw
(with the cut under its back skirt removed, it hits the jaw: negative control); the rear jaw, both
keys' paths from fully above the jaws down to seated, and the pole clear the box, the lid and the
rear posts' antennas; the three rear posts' jacks, nuts and antenna bases clear the base and the
lid; every post stands on the bed with its shaft open; inside, the box is the flat-floor base's.
The loaded box without its jaw stays within the dead load the clamp is sized for, and so does the
moment it and the jaw put on the pole. The enclosure build echoes the joint's estimate
(`ROUND JAW`) and fails under 3 times.

## Before: 2026-12-20

The owner's first 8 in front jaw broke under load. That update made the clamp taller (64 → 110
mm), the rear jaw's wall thicker (10 → 15 mm), the rails wider and further out (half-span 17 → 21
mm at the bottom), and the keys' side walls thicker (5 → 10 mm) and longer (64 → 124 mm), so that
they reach the top of the rails. The rear jaw and keys printed before 2026-12-20 do not fit the
current rails. That update also stiffened the separate front jaw's saddle, which the one-piece
base replaces.
