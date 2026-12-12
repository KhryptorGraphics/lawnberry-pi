# DO NOT MERGE — unverified address rewrite

This branch is a **draft** of the HaLow address change, kept only so the work is not lost. It must
not be merged as-is. Two classes of defect:

## 1. Provenance is false

The rewrite replaced `192.168.1.61` with `192.168.1.36` mechanically, including text and output that
were **captured from the board on 2026-12-07**. Those lines now claim a measurement of `.36` that
nobody took, for example `hardware/halow/orange-pi/ap/README.md` ("captured from the board" and
"`br-ap` ... holding only `192.168.1.36/32`") and the probe results in `docs/runbooks/halow-range.md`
(`3 of 3 answered, 4.0/4.5/4.9 ms`). The captured value was `.61`; re-dating or re-addressing a
captured reading is never acceptable.

## 2. The radio-side address is unconfirmed

`.36` is confirmed only as the Orange Pi AP's **2.4 GHz Wi-Fi** address (user, 2026-12-12). Nothing
has verified that the AP's `br-ap` holds the same value on the HaLow side, and `HALOW_PEER_ADDR`
probes exactly that. `br-ap` must stay at `.61` until measured, annotated with the Wi-Fi change.

Station addressing used here is also stale: the shed Pi 5 is `192.168.1.60` on Wi-Fi with HaLow lease
`192.168.1.184`, not the `192.168.1.197` written in this draft.

## What the clean rewrite must do

- keep measured/captured rows at their original addresses, annotated rather than rewritten;
- change only current-state references to `.36`, and mark the radio side as unverified;
- use `.60` / `.184` for the shed Pi 5, whichever is the actual NAT lease, and leave the other
  hosts' addresses (192.168.1.140 jump host, .131 install record, .53 workshop, .50.x NAT mode)
  untouched.
