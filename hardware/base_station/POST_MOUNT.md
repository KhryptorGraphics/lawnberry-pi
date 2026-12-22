# Fixed-fit post mount

The two PETG halves close around a **3.75 in (95.25 mm) square post**. The rigid opening is
**96.85 × 96.85 mm**, 1 mm wider in both axes than the previous print (0.80 mm per face
on a centered nominal post). Measure both axes at the mounting height. Paint, swelling, corner
shape and print error can change the fit. This is not an adjustable clamp.
The collar's front face sits **38 mm** behind the box back wall to clear the reinforced hanger.

The receiver has **2.7 mm of material** beside the widest cut, up from 1 mm. The vertical
dovetail shoulders have a 3 mm nominal flare per side and resist pull-apart in the print layers.

The front half uses a **16 mm** saddle floor and shelf arms (up from 10 mm) with a taller tapered
backing into the collar. See [the mount interface](MOUNT_INTERFACE.md#current-reinforced-saddle)
for the load comparison. Reprint the box base and front half together: the older hanger does not
fit the 11.1 mm tongues. The dovetails and rear half are unchanged.

| Print one of each | Purpose |
|---|---|
| [`post_mount_frame_print.stl`](post_mount_frame_print.stl) | Front half with reinforced dovetail receivers and the strengthened saddle. |
| [`post_mount_mechanisms_print.stl`](post_mount_mechanisms_print.stl) | Rear half with captured dovetail rails and integral anti-lift snap tabs (unchanged). |

Print the two parts flat as exported, in PETG. Keep support out of the rail sockets.
Inspect the short latch-keeper bridges and the saddle in the slicer. The earlier 80 mm box hanger
does not fit this saddle.

## Install

1. Establish a **positive lower stop** at the mounting height before hanging the enclosure.
   The collar does not tighten; do not rely on friction or the latch tabs to keep it from sliding
   down a vertical post. Use an independent safety tether whenever a fall could cause harm.
2. Hold the saddle half against the pole. Place the rear half against the other face, about 31 mm
   above the front half. Align both dovetails and slide the rear half down until **both tabs click**.
   The dovetails resist pull-apart loads; the tabs only block lifting the rear half off the rails.
   Verify both rails are fully engaged before loading. Do not force a tight or partially seated joint.
3. With the box unloaded, verify the stop supports the collar and the clamp does not shift. Then lower
   the enclosure onto the [saddle](MOUNT_INTERFACE.md). Check that the box latch engages.
4. To remove, take off the enclosure first. Flex both tabs outward just enough to clear their
   keepers, then slide the rear half up and lift it off the pole. Do not pry the halves apart.

Run `python3 probe_post_mount.py` for the mesh, square fit, rail capture and wall thickness, latch, saddle
keep-out, and enclosure descent checks. Test the actual print under a representative load at
ground level before installation; the geometric checks do not establish a safe working load.
