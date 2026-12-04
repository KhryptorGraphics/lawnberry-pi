---
name: LawnBerry Pi
description: A neon field-terminal for a real autonomous mower — cyan/magenta signal glow, chamfered panels, monospace readouts. Covers the app shell and Dashboard; task-oriented routes (Manual Control/Settings/Maps/Planning/Mission Planner) run a second, calmer "Ready Room" dialect documented in prose below — see Overview.
colors:
  signal-cyan: "#00ffff"
  reactor-magenta: "#ff00ff"
  void-violet: "#2d1b69"
  void-black: "#0a0a0a"
  panel-navy: "#16213e"
  status-green: "#00ff00"
  status-yellow: "#ffff00"
  status-red: "#ff0040"
  status-orange: "#ff6600"
  focus-mint: "#00ff92"
  status-fault-text: "#ff7090"
  status-unknown: "#9db0c6"
typography:
  display:
    fontFamily: "'Orbitron', 'Courier New', monospace"
    fontSize: "2rem"
    fontWeight: 900
    lineHeight: 1.1
    letterSpacing: "3px"
  title:
    fontFamily: "'Courier New', 'Consolas', monospace"
    fontSize: "1.4rem"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "2px"
  label:
    fontFamily: "'Courier New', 'Consolas', monospace"
    fontSize: "0.9rem"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "2px"
rounded:
  sm: "4px"
  md: "6px"
  lg: "8px"
spacing:
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.panel-navy}"
    textColor: "{colors.signal-cyan}"
    rounded: "{rounded.md}"
    padding: "19px 24px"
  button-primary-hover:
    backgroundColor: "{colors.signal-cyan}"
    textColor: "#000000"
  card-primary:
    backgroundColor: "{colors.panel-navy}"
    textColor: "{colors.signal-cyan}"
    rounded: "{rounded.lg}"
---

# Design System: LawnBerry Pi

## Overview

**Creative North Star: "The Neon Field Terminal"**

The dashboard reads as a hardened diagnostic console bolted to real outdoor hardware, not a consumer app. Every surface is dark-void black shading into deep navy, lit from within by cyan signal glow with magenta as its rare second harmonic. Panels are chamfered like an equipment enclosure rather than softly rounded like a phone app; the interface is meant to feel monitored and alive — animated grid lines drift underneath, a scanline sweeps the header, metric values hum with an underline pulse — because the thing it's showing you is a machine that is actually moving outside, right now.

This is a single-operator instrument panel, not a marketed product surface (`PRODUCT.md`): legibility and honest machine-state read outrank charm. Nothing here should look calm when the mower isn't calm — the emergency-stop button's flashing red glow is not decoration, it's the same visual grammar as everything else turned up to its most urgent setting.

**Formerly confirmed anti-reference, now closed:** AI & Model Control and Telemetry were retheme onto the Neon Field Terminal (they anchor on `MetricWidget.vue`, already cyan); Manual Control (`TractorControlView.vue`, the one manual-control page since the push-mower `ControlView.vue` was removed) was retheme onto the Ready Room. No plain white admin-panel views remain — see the route map below.

**Two sanctioned dark systems, not one.** An earlier pass of this document overstated how far the Neon Field Terminal actually reaches. It is the truth for the persistent app shell (`App.vue`'s header/nav/footer/grid backdrop, present on every route), the Dashboard route's own card grid (`dashboard/*.vue`, `MetricWidget.vue`), and — as of the most recent pass — AI Control and Telemetry. Manual Control, Settings, Maps, Planning, and Mission Planner run a second, internally consistent dialect: **"The Ready Room"** (see below). Both are sanctioned; neither is drift against the other.

**Known residual seam, not yet resolved:** `components/RtkDiagnosticsPanel.vue` is a shared child component styled for the Ready Room (green accent, small radius) — correct for two of its three consumers (`SettingsView.vue`, `RtkDiagnosticsView.vue`, both Ready Room), but it's also embedded inside `TelemetryView.vue`, which is Neon Field Terminal (cyan). The panel renders correctly on its own terms but its green Refresh button and heading sit visibly against Telemetry's cyan card grid — a real, visible dialect seam confirmed by screenshot, not yet fixed. Resolving it cleanly needs either a per-parent color override (a `variant` prop) or accepting the seam as a deliberate "diagnostics panel is always green" exception; neither has been decided.

**Full route map:**
| Route | Dialect |
|---|---|
| Dashboard (`/`) | Neon Field Terminal |
| Login (`/login`) | Neon Field Terminal (retro-card shell; no nav/data chrome of its own) |
| AI Control (`/ai`) | Neon Field Terminal (anchors on `MetricWidget.vue`, 6 instances) |
| Controllers (`/controllers`) | Neon Field Terminal (its own primitives in `assets/terminal.css`: panels, alerts, label/value rows; see "The Controllers page") |
| Telemetry (`/telemetry`) | Neon Field Terminal (anchors on `MetricWidget.vue`, 9 instances) — embeds the Ready Room-styled `RtkDiagnosticsPanel`, a known residual seam, see above |
| Manual Control (`/tractor`; `/control` redirects here), Settings, Maps, Planning, Mission Planner | Ready Room |
| Diagnostics (`/diagnostics`) | Terminal panels (`assets/terminal.css`: `t-panel`, `t-kv`, `t-alert`, `t-btn`), the same vocabulary as Controllers |
| Teach (`/teach`) | Terminal panels, with a sans-serif body for its forms. The map (`components/teach/TeachMap.vue`) is display only; the step's actions sit in a bar that sticks just above the dock. See "The Teach page" |
| Panels added 2026-11-22 inside Ready Room routes: aerial imagery and coverage preview (Maps), schedules, due reminders, history, patterns and weather (Planning), GPS policy (Settings) | Terminal panels. These sit beside older Ready Room cards on the same page: a visible dialect seam, accepted for now so every new status-and-form panel shares one vocabulary. Not yet decided whether the older cards move to it. |
| RTK Diagnostics (`/rtk`) | Ready Room (`RtkDiagnosticsPanel` runs on `var(--secondary-dark)`/`var(--primary-light)`/`var(--accent-green)`, small radius, no chamfer — despite an unrelated `theme.css` backfill comment that might read otherwise) |
| Docs Hub (`/docs`) | Ready Room (its accent is `#00ff92`, `--accent-green`'s exact value; borders stay its own `#2c3e50` slate, not Signal Cyan — a Read-mode surface, not an instrument panel, so it doesn't take the Terminal's chrome-level cyan borders even though its accent matches the Ready Room's green) |

**Key Characteristics (Neon Field Terminal — chrome + Dashboard):**
- Void-black-to-navy surfaces lit by cyan glow, magenta used only as a rare second signal
- Chamfered (clipped-corner) panels and pills instead of soft rounded corners
- Heavy, continuous ambient motion: pulsing grid, scanning header sweep, breathing glows
- Monospace type on chrome and metric readouts — this is a readout, not a magazine
- Elevation is glow, not shadow

### The Ready Room (Manual Control · Settings · Maps · Planning · Mission Planner)

Where the Neon Field Terminal is a readout you watch, the Ready Room is a console you work from — filling in schedules, drawing zones, adjusting settings, dispatching missions. It's the same machine, viewed from the desk instead of the field: still dark, still hardware-adjacent, but calmer and denser, because these screens ask the operator to read forms and make decisions rather than glance at a number.

**Key Characteristics:**
- Same void-black-to-navy neutrals as the Terminal, but **Go Mint** (`#00ff92`, `var(--accent-green)`) is the primary accent instead of cyan — success, active, and "you are here" states all key off it.
- Small border-radius everywhere (4–8px). No chamfer — clipped corners are chrome-only, reserved for the persistent nav/pills.
- Flat 1px borders and a hover color shift (border brightens to the accent) instead of glow shadows. No ambient motion, no scanline, no breathing glow.
- Body/UI typeface is the browser's default system sans-serif (this app's global `body` font — see Typography), not monospace. Denser, more legible for forms and tables at length; the Terminal's instrument-panel monospace stays where it earns its keep, on metrics and chrome.
- Status colors are tokenized in `assets/theme.css` (`--danger: #ff4343`, `--warning: #ffc107`, `--info: #17a2b8`, `--accent-green: #00ff92`) and shared across every Ready Room view. These are this dialect's own palette — don't substitute the Terminal's Emergency Red/Caution Yellow/Signal Cyan here, and don't pull the Ready Room's mint into a Dashboard card.

These tokens live in `theme.css`, not in this file's YAML frontmatter — the frontmatter and `.impeccable/design.json` sidecar describe the Neon Field Terminal only, so the automated drift detector keeps checking Dashboard/chrome work against cyan without false-flagging Ready Room work for not being cyan.

## Colors

Near-black voids lit by cyan signal glow, with a magenta second harmonic reserved for rare high-drama moments (title gradient, header scanline) and a deep violet used structurally in the header/footer gradient.

### Primary
- **Signal Cyan** (`#00ffff`): the dominant color of the entire system — borders, body text inside cards, icon glow, nav links, focus/hover glow. If a surface reads as "on", it's glowing cyan.

### Secondary
- **Reactor Magenta** (`#ff00ff`): the system's second harmonic. Appears as a gradient partner to cyan (title text gradient, header top-edge scanline) and, standing alone, in exactly one place: the SIMULATED marker (see Status & Feedback). It is never a decorative fill or border. Its rarity is the point.

### Tertiary
- **Void Violet** (`#2d1b69`): the structural midpoint of the header/footer gradient (`#1a1a1a → #2d1b69 → #0d0d0d`). Gives the chrome depth without introducing a third competing accent.

### Neutral
- **Void Black** (`#0a0a0a`): app background and the outer stops of every card gradient.
- **Panel Navy** (`#16213e`, with `#1a1a2e` / `#0f0f23` as gradient partners): the card surface itself — a three-stop diagonal gradient, never a flat fill.

### Status & Feedback
- **Go Green** (`#00ff00`): online/active indicators, the "start" control's hover state.
- **Focus Mint** (`#00ff92`): form-field focus rings and the boundary-editor's drawn geometry — a distinct green from Go Green, reserved for "you are actively editing this."
- **Caution Yellow** (`#ffff00`): warning indicators, the "pause" control's hover state, trend-neutral metric readouts.
- **Alert Orange** (`#ff6600`): the "stop" control's hover state — one step below emergency.
- **Emergency Red** (`#ff0040`, `--status-fault`): offline/error indicators and the emergency-stop control. The E-stop button is a solid red fill with dark text (5.0:1) on every route. The `emergencyFlash` alarm animation runs only while something is wrong — the E-stop is latched, or a stop request was not confirmed — so the one urgency animation always means a real state.
- **Fault text** (`#ff7090`, `--status-fault-text`): the same red, lightened, for small red text on navy or violet chrome, where pure Emergency Red only reaches 3.6–4.0:1.
- **Unknown** (`#9db0c6`, `--status-unknown`): a state that is not known. Never drawn as "ok" or as real hardware; unknown pills use a dashed border.
- **Simulated** (`--status-sim`, Reactor Magenta): data that comes from `SIM_MODE`, not from the machine. This is magenta's one standalone meaning — see the One Signal Rule. The marker is a filled, hatched magenta pill plus a hatched edge on the dock, so it reads without colour vision.

### Named Rules
**The One Signal Rule.** Cyan is the interface's default voice. Every other color — magenta, violet, the status palette — earns its appearance by meaning something specific (a second harmonic, a structural gradient stop, a state). A screen that reaches for magenta or a status color without a reason has broken character.

### Tokens

Every colour, radius, space, type size, focus ring and duration is a custom property in `frontend/src/assets/theme.css`; views and components reference tokens, not hex literals. The layer has primitives (`--signal-cyan`, `--cyan-rgb` and the other `--*-rgb` triplets for alpha use), roles (`--surface-0/1/2`, `--surface-chrome`, `--surface-panel`, `--text`, `--text-muted`, `--text-on-accent`, `--border`, `--border-strong`), status roles (`--status-ok/warn/fault/unknown/sim` for the Terminal and shell; `--accent-green`, `--danger`, `--warning`, `--info` for the Ready Room), and scales (`--space-*`, `--radius-*`, `--text-*`, `--dur-*`, `--touch-min` 44px, `--touch-estop` 56px). Glows multiply their alpha by `--glow-alpha`, and ambient loops read `--ambient-motion`.

**Sunlight variant** (`[data-theme="pro"]`, the header's Sunlight toggle): token overrides only. Pure black surfaces, white text, opaque borders, `--glow-alpha: 0`, `--ambient-motion: paused`. Hues and status meanings do not change. It is for a phone or tablet in direct sun, not a third dialect.

Measured contrast (WCAG 2.x): `--text` on `--surface-0` 17.2:1, on `--surface-1` 16.0:1; `--text-muted` on `--surface-0` 8.9:1, on Panel Navy 7.2:1; Signal Cyan on `--surface-0` 15.8:1, on Void Violet 11.4:1; `--status-ok` 14.4:1, `--status-warn` 18.4:1, `--status-fault` 5.0:1 on `--surface-0`; `--status-fault-text` on Panel Navy 6.0:1, on Void Violet 5.4:1; `--status-sim` on `--surface-0` 6.3:1; `--text-on-accent` on `--status-fault` 5.0:1, on `--status-sim` 6.3:1, on `--accent-green` 14.8:1, on `--danger` 5.8:1, on `--info` 6.5:1; black on `--warning` 12.9:1. White on `--danger` (3.4:1) and on `--info` (3.0:1) fail, which is why those buttons use dark text.

## Typography

**Display Font:** `'Orbitron', 'Courier New', monospace`
**Body/Chrome Font:** `'Courier New', 'Consolas', monospace`

**Character:** Monospace everywhere, uppercase almost everywhere, wide letter-spacing — this is meant to read as instrumentation, not prose.

**Loading:** `Orbitron` is self-hosted as a variable woff2 (`frontend/src/assets/fonts/orbitron-latin-wght-normal.woff2`, weights 400–900, SIL OFL) and declared with `@font-face` and `font-display: swap` in `assets/theme.css`. No CDN is used: the mower's network often has no internet. Use it through `var(--font-display)`; chrome and readouts use `var(--font-mono)`.

**Scope:** this typography — including "monospace everywhere" — describes the app shell and Dashboard route only. The Ready Room dialect (Control, Settings, Maps, Planning, Mission Planner) intentionally uses the app's global `body` font (a system sans-serif stack, `main.css`) instead: denser and more legible for the forms, lists, and tables those views are built from. Don't add a monospace override to a Ready Room view to "match the system" — that would be importing a Dashboard convention into a dialect that deliberately doesn't use it.

### Hierarchy
- **Display** (900, 2rem, letter-spacing 3px, uppercase): metric readouts inside cards (`VELOCITY`, `42 MPH`) — the number the operator scans for first.
- **Title** (700, 1.4rem, letter-spacing 2px, uppercase, cyan→magenta→cyan gradient text): the app brand title only.
- **Card Header** (700, 1.1rem, letter-spacing 2px, uppercase, cyan with soft text-shadow glow): card/section titles.
- **Label** (600–700, 0.9rem, letter-spacing 0.7–2px, uppercase): nav links, buttons, status-bar text.
- **Body** (inherits card color, no dedicated prose role): this system has no paragraph-copy typography role — it displays data, not editorial text.

### Named Rules
**The All-Caps Instrument Rule.** Interactive and label text is uppercase with positive letter-spacing almost without exception. Sentence case reads as a foreign, softer register this system doesn't use.

## Layout

Single fixed app shell: a gradient header (brand, nav, Sunlight toggle), a centered `max-width: 1400px` main content column, and a gradient **dock** that is sticky to the bottom of the viewport — all persistent across routes. The dock holds the live status pills (link, simulated/real data, E-stop latch, telemetry age) and the E-stop control; it sits at `--z-dock`, above every menu and modal, so nothing ever covers the E-stop. `.app-main` uses `padding: 2rem` (`1rem` under 768px). A fixed `.retro-grid-bg` (animated cyan grid lines + soft radial magenta/cyan blooms) sits behind everything (`z-index: 0`, `pointer-events: none`), giving every route the same ambient "console" backdrop regardless of its own content — this part is universal.

What fills that shell differs by route. The Dashboard is a card grid of `.retro-card` instances (see Components), one per sensor/metric/control cluster. The Ready Room routes (Control, Settings, Maps, Planning, Mission Planner) are mostly forms, lists, and toolbars rather than card grids — structured for scanning and data entry, still sitting on the same void-black backdrop, just built from the Ready Room's own component set (see Ready Room Components, below) instead of `.retro-card`.

Responsive behavior: one header row at ≥1400px; below that the links take their own row under the brand; at ≤768px they collapse behind a menu button into a two-column grid of 44px targets. The dock keeps the status pills on the left (they wrap) and the E-stop on the right at every width down to 360px. At 480px and below the pills are a two-column block, and the ones that are fine fold behind a "Status" button (see E-stop dock); the E-stop control, the latch pill and the Data pill never fold.

## Elevation & Depth

No traditional drop shadows for hierarchy. Depth is conveyed by **glow intensity**: cards sit on `box-shadow` stacks that combine an outer cyan glow, a tighter inner glow, and an inset highlight/shading — `backdrop-filter: blur(10px)` behind everything reinforces the sense of a lit panel over a dim void rather than a card over a page. Hover states don't just lighten, they intensify: `.retro-card:hover` lifts 4px and boosts every glow layer's spread and opacity together.

### Shadow Vocabulary
- **Card rest** (`0 8px 32px rgba(0,255,255,.3), 0 0 20px rgba(0,255,255,.2), inset 0 1px 0 rgba(255,255,255,.1), inset 0 0 30px rgba(0,255,255,.05)`): default card elevation.
- **Card hover** (`0 12px 40px rgba(0,255,255,.4), 0 0 30px rgba(0,255,255,.3), inset 0 1px 0 rgba(255,255,255,.2), inset 0 0 40px rgba(0,255,255,.1)`): interactive lift.
- **Emergency pulse** (`emergencyFlash`: alternates `0 0 20px rgba(255,0,64,.8)` ↔ `0 0 40px rgba(255,0,64,1)`, 1s infinite, and only while the E-stop is latched or a stop is unconfirmed): the one shadow that is itself an animation, reserved for the emergency-stop control.

### Named Rules
**The Glow-Not-Shadow Rule.** Nothing in this system gets a neutral gray drop shadow. If an element needs to lift off the surface, it gets a colored glow keyed to its own state color (cyan by default, its status color otherwise). This rule is scoped to the Neon Field Terminal (chrome + Dashboard). The Ready Room dialect doesn't glow at all: its cards and buttons sit on flat 1px borders and communicate "elevated" or "active" with a border-color shift to `var(--accent-green)` on hover/focus, not a shadow of any kind. That's a real, deliberate difference — not an unfinished glow.

## Shapes

Two coexisting corner languages within the Neon Field Terminal, used deliberately for different things. **Cards and buttons** use conventional small-radius corners (4–8px) — see `rounded` tokens. **Nav links, the sign-in pill, and status-bar pills** are chamfered instead: `clip-path: polygon(6px 0, 100% 0, calc(100% - 6px) 100%, 0 100%)` (pills use a tighter 5px chamfer) — a beveled, cut-corner silhouette that reads as equipment rather than software chrome.

The Ready Room dialect doesn't use chamfer at all — every card, button, badge, and input there is small-radius (4–8px), full stop. Chamfer is chrome-only: it belongs to `App.vue`'s persistent nav/pills, which render on every route including Ready Room ones, but it doesn't spread into the Ready Room's own content.

### Named Rules
**The Chamfered Panel Rule.** Within the Neon Field Terminal: anything that behaves like a physical control or status readout (a nav tab, a status pill, a hardware-adjacent control) gets clipped corners, not rounded ones; anything that behaves like a content container (a card, a form field) gets a small border-radius instead. Don't mix the two on the same element. This rule doesn't reach into the Ready Room — see above.

## Components

### Buttons
- **Shape:** `border-radius: 6px` (`{rounded.md}`), never chamfered.
- **Primary (`.retro-btn`):** three-stop dark navy gradient background (`#1a1a2e → #16213e → #0f0f23`), 2px solid cyan border, cyan Orbitron-stack text, subtle rest glow (`0 4px 15px rgba(0,255,255,.2)`), a diagonal light-sweep pseudo-element that travels across on hover.
- **Hover/Focus:** background inverts to a cyan→black gradient, text goes near-black, glow intensifies to `0 0 20px rgba(0,255,255,.8)`.
- **State variants:** each mission-control action gets its own hover accent color while sharing the same shell — start (green), pause (yellow), stop (orange), emergency (red, plus the `emergencyFlash` animation instead of a static hover state).

### Cards (`.retro-card`)
- **Corner Style:** 8px radius (`{rounded.lg}`).
- **Background:** navy diagonal gradient (Panel Navy family), never flat.
- **Border:** 2px solid Signal Cyan.
- **Shadow Strategy:** see Elevation & Depth — glow stack, intensifies on hover with a 4px lift.
- **Header:** `rgba(0,255,255,.1)` wash, 1px cyan bottom border, uppercase Card Header type with text-shadow glow.
- **Signature detail:** a 1px top-edge gradient line that animates side to side (`borderScan`, 3s) — every card has a faint "still scanning" tell even at rest.

### Inputs / Fields
- **Style:** flat panel background (`var(--primary-dark)`), 1px border in the muted panel-light token, 4px radius — noticeably calmer than cards or buttons; fields are where the operator types, not where the system performs.
- **Focus:** border switches to Focus Mint with a soft `0 0 0 2px rgba(0,255,146,.2)` ring — deliberately a different green from the Go Green status color, so "you're editing" never reads as "system is online."

### Navigation
- **Style:** chamfered pill links (see Shapes), uppercase, 0.9rem, 44px tall, cyan on transparent-cyan wash; active/hover state adds a solid cyan border, a stronger wash and text-shadow together — there's no separate "active" color, only "more glow."
- **Source:** the header nav and the command palette both render from `frontend/src/router/nav.ts`.
- **Mobile:** collapses behind a menu button at ≤768px into a two-column grid; the links drop the chamfer for a small radius there so the focus ring and the full 44px target stay visible.

### E-stop dock
- **E-stop button (`components/shell/EStopControl.vue`):** solid Emergency Red, dark Orbitron label, never disabled. It calls the one `emergencyStop()` in `services/api.ts`. **It is one fixed box** (132 x 56 px, 124 x 56 px at 480 px and below), pinned to the bottom-right of a dock that is `position: fixed`, with the label clipped to the box. Nothing may change its size or position: not a font loading, a status pill appearing or unfolding, a banner in the dock, or the page behind it. `tests/e2e/estop-hammer.spec.ts` samples its box on every animation frame and fails on a second box.
- **States:** idle; sending (`role="status"`); latched (`role="alert"`, with a "Clear E-stop" button that asks for confirmation); stop not confirmed (`role="alert"` — shown instead of a latch when the request fails). A latch the backend set without confirming every actuator safe (HTTP 500 with a `detail`) shows "Stop not fully confirmed" beside the latch, never plain "latched".
- **Refused clear:** the reason stays in the dock until dismissed, retried or cleared, as an `alert` inside the latched banner: 503 "disabled in config" (set `enabled: true`, restart), 409 "interlock still active" (each interlock named in words), or no answer ("the latch is still set"). It is compact (one line of cause, the action, the backend's own words folded under "More detail", capped at 30vh and scrolling inside itself) so it can never take a phone screen from the page behind it.
- **Status pills (`components/shell/StatusBar.vue`):** chamfered, mono, uppercase; border and value take the status role colour. Stale telemetry gets a dashed border and its age, and the main content dims until data is live again. Five standing pills: Link, Data (simulated or real), E-stop latch, Controllers, Telemetry age. Two more exist only while they have something to say, so they take no room when all is well and never fold: **Mow: Due N** (warning tone, links to `/planning`) while a mowing reminder is due, and **Diagnostics: N faults** (fault tone, links to `/diagnostics`) while the diagnostics summary reports a faulted service. The E-stop pill reads **Unconfirmed** while a stop has not landed on every output, whatever the latch.
- **Controllers pill:** the state of the dual-controller link, and a link to `/controllers`. Precedence is fault latched, peer lost, link error, late, stale, not configured, ok. A fault keeps its tone when the data goes stale and says so; an ok or late reading that stopped arriving becomes "Stale". Not configured is dashed (unknown), simulated is the hatched magenta fill, an ok link is green. Words, not just colour: "Fault latched", "Peer lost", "Late", "Stale", "Not configured", "Simulated ok".
- **Phone collapse (`utils/statusBarLayout.ts`):** at 480px and below a pill folds behind the "Status +N" button only while it is nominal (tone ok or signal). The E-stop pill and the Data pill are pinned and never fold; anything late, lost, latched, stale, unknown, not configured or simulated stays in the open. So the bar can only get quieter when nothing needs reading. The button names what it holds in its accessible label and has `aria-expanded`; interactive pills are 44px on a coarse pointer.

### Signature Component: the ambient grid backdrop
A fixed, full-viewport layer (`.retro-grid-bg`) behind every route: two 1px cyan grid-line gradients plus two soft radial magenta/cyan blooms, animated on two independent loops (a 6s opacity pulse, a 20s positional drift). It's the one element that never depends on route state — it's the room the interface lives in, not a piece of content.

## Ready Room Components

The second dialect (Control, Settings, Maps, Planning, Mission Planner). Tokens live in `assets/theme.css`, not in this file's frontmatter.

- **Buttons (`.btn`, `.btn-primary`, `.btn-success`, `.btn-warning`, `.btn-danger`, `.btn-info`):** flat fill, `border-radius: 6px`, no border, no glow. `.btn-primary` uses `var(--accent-green)` background with `var(--primary-dark)` text (a bright-on-dark pairing, not white-on-color — plain white text on the mint accent fails contrast). `.btn-success` matches `.btn-primary`'s pairing. `.btn-warning` is `var(--warning)` with black text. `.btn-danger`/`.btn-info` use `var(--danger)`/`var(--info)` with `var(--text-on-accent)` dark text (white fails contrast on both). Hover is a `translateY(-2px)` lift, not a color invert.
- **Cards (`.card`, `.job-item`, `.zone-card`, etc.):** `var(--primary-dark)` background, `1px solid var(--primary-light)` border, 8px radius. Hover/active swaps the border to `var(--accent-green)` — no shadow, no lift beyond an occasional `translateY(-2px)` on directly-clickable cards.
- **Status badges/pills (`.status-*`, `.priority-*`, `.condition-*`, `.level-*`):** a translucent tint of the status color as background (`rgba(r,g,b,0.2)`) with a matching solid border and text color, keyed to `var(--accent-green)`/`var(--danger)`/`var(--warning)`/`var(--info)`. Small radius (4px), never chamfered.
- **Inputs:** same flat-panel/small-radius language as the Neon Field Terminal's Field Input, but in the system sans-serif rather than monospace, and focus rings key to `var(--accent-green)` rather than Focus Mint (the Ready Room doesn't distinguish a separate "editing" green from its "success" green the way the Terminal does).

### Control surfaces (Manual Control)

`/tractor` is a Ready Room page that moves a real machine. Its conventions, for any control that can cause motion:

- **A control names what it does and why it is unavailable.** A locked control stays visible, is disabled, and carries its reason in words beside it (short: "E-stop latched.", "Not authorised: press Authorise."); the long explanation lives once, in a banner above. Safe-direction controls (neutral, blade off, revoke, mark engine off) are locked only by what the backend itself refuses (disabled in config).
- **A refusal is shown next to the control that caused it, in the backend's words** (`role="alert"`, danger tint, border plus text, never colour alone). A command with no answer says "not confirmed", never "done".
- **Press-and-hold starter** (`components/tractor/StarterHold.vue`): one 84 px button, `touch-action: none`, no long-press callout. It shows cranking time against the maximum and the live reason a crank ended; the rest countdown after a refusal; the interlocks that block it, in words; and that starting needs a person at the mower with both levers in park. Every way the hold can end (release, pointer cancel, sliding off, blur, page hidden, route change, link loss, E-stop) stops the starter at once.
- **Levers** (`LeverSlider.vue`): a 44 px track with a 32 px thumb, a fixed neutral detent mark, "commanded" and "mower reports" shown separately when they differ, `aria-valuetext` in words, Escape to neutral. "Spring to neutral on release" is a labelled option that defaults on. "Both levers to neutral" is a full-width 56 px control.
- **The machine picture** is a two-column label-over-value grid. Engine state says "assumed running, no engine sensor" because there is no engine-run sensor (Dashboard's engine card says "assumed running" too). Interlocks list what is not met first and with its consequence; the met ones fold into one line. When the backend sends its own interlock list it replaces the one derived in the client, and it has three states, not two: met, not met, and inactive (not working or switched off in config, so it stops nothing), drawn dashed in the warning tone and never as a pass. The starter's maximum crank, rest and tap limits are shown from the state.
- **Tilt protection not active** (`components/TiltWarning.vue`, on `/tractor`, `/controllers` and `/telemetry`): a static, persistent block at the top of the page when the tilt reading is missing, reads exactly 0 and 0 (the IMU driver is a stub today), or the backend says protection is not active. It has a solid `--danger` (Ready Room) or `--status-fault` (Terminal) border, a filled "Not active" tag, one sentence on what to do (keep it off slopes) and the cause behind a "Why" disclosure. It does not animate and cannot be dismissed: only the E-stop gets an alarm animation.
- **One "not available" block** (`components/ui/NotAvailable.vue`): every state the system cannot read, cannot do or is only pretending to (not available, not wired, not configured, not fitted, simulated) is the same block in both dialects: a dashed tag with the kind in words (a filled magenta tag for simulated), what is missing, the reason in the backend's own sentence when it sent one, and "What to do" for the owner. It is used for the controller link, relays, steering source, HaLow, power channels and the battery, the engine-run sensor and engine-kill output, weather, coverage patterns, the GPS policy's simulated reading, and the position and heading read-out (`components/ui/PositionTrust.vue`: a stale fix is drawn as no position, and a missing heading shows the estimator's reason, for example "drive forward a few metres"). Tilt protection keeps its own louder block (`TiltWarning.vue`) because it is a safety warning, not a missing reading.
- **A stop that is not confirmed** (`components/tractor/StopUnconfirmedBanner.vue`, on `/tractor` and in the dock on every route): fault tone, a 2 px border that alternates and a blinking dot (both stop for `prefers-reduced-motion`), the outputs not confirmed, the backend's sentence, and that the mower re-sends neutral every second. Drive, throttle, blade-on and the starter are locked with the short reason "Stop not confirmed." beside them.
- **Stored secrets** (`components/settings/StoredSecrets.vue`, Settings): a secret is shown as "Configured ••••abcd" (the last four characters, in mono) or "Not configured", never in full, with Replace (a password field, sent with the group's next save, not shown again), Remove and Undo. A secret nothing reads (the old maps key) has no Replace. Untouched secrets are not sent.
- **No data is not zero.** A panel the backend has nothing for says "Not available" and why (Planning: job history, schedules, patterns; the tilt limit). It never shows a seeded or invented value, and a value that was never read shows as unknown, never as ok.

## The Controllers page (Terminal dialect)

`/controllers` is a Neon Field Terminal page that reports the dual-controller link (Raspberry Pi 5 primary, Libre Alta backup). Its primitives are in `frontend/src/assets/terminal.css` and use tokens only: `.t-panel` (2px cyan border, small radius, glow; the border takes the state colour only for a fault or warning), `.t-alert` (a stated condition with its own tone, a full 1px border, never a thick side stripe), `.t-kv` (label and value rows that stack on a phone), `.t-btn` (the Terminal's primary button grammar). `components/controllers/StatusBadge.vue` is the one readout: the tone is a colour and a shape (unknown is dashed with no dot, simulated is filled and hatched, a stale reading is dashed), and the words always carry the meaning.

The rule of the page, and of every panel on it: the backend reports many things as not configured, not wired, no read-back, unavailable, unknown or simulated, and each of those is drawn as itself with the backend's own sentence about what is missing. A missing value is "not reported", never 0 and never blank; an unknown is never green; simulated data is never drawn as real. Reported ages are shown as reported (the heartbeat age is not counted forward on the client, because it is a 1 Hz report of a 200 ms heartbeat), and "report received N s ago" is a separate fact. A latched fault with a healthy peer shows both. The page says plainly that it reports the link and that the software does not yet act on a lost peer; what the design says should happen is presented as designed, not wired. Re-arm is labelled as clearing the displayed fault, asks first, and shows a refusal in the backend's words.

## The Teach page (`/teach`)

The operator drives the mower by hand and the page records where it went. It is a three-step page (start, record, review) built from Terminal panels, and it has no control that moves the mower.

- **The map** (`components/teach/TeachMap.vue`) is aerial imagery with the saved boundary and exclusions drawn thin and dashed for reference. The live trace is `--status-ok`; RTK float stretches are drawn over it dotted in `--status-warn`; the reviewed shape is Signal Cyan; a closing segment is dashed `--text`; a problem location is a `--status-fault` ring. Every colour has its own line pattern or shape and a legend entry, so none is read by colour alone. No layer takes a click. Leaflet's panes are held inside the map box (`isolation: isolate`).
- **Fix quality is always on screen**, before a recording starts too: a badge in words (Good: recorded / Float: flagged / Not recorded / No position), the backend's sentence, RTK state, accuracy against the limit, and age. No usable position is the shared not-available block.
- **A drop in quality is an alert** (`role="alert"`) above the map the moment points stop being recorded, with the counts of what was not recorded and why, in words.
- **The action bar** sticks just above the dock (`bottom: var(--dock-height)`), never over the E-stop: one or two full-width 56 px buttons for the current step (Start recording; Pause or Resume, and Stop and review; Save and Discard). Stop, Save, Discard and Delete ask first; the confirmations say that saving starts nothing.
- **Review**: a simplify slider (0 to 1 m) redraws the shape as it moves; points kept, area, perimeter or length, the gap to the start and the closing line; problems listed with "Must be fixed" first and "Show on the map" where the backend names a place. Save is locked, with the reason, while a blocking problem exists.

## Do's and Don'ts

### Do:
- **Do** pick the dialect by route, not by habit: a new Dashboard panel or shell element defaults to the Neon Field Terminal (void-black/navy gradient surface, 2px cyan border, glow-based elevation, monospace chrome type); a new Control/Settings/Maps/Planning/Mission-Planner panel defaults to the Ready Room (`theme.css` tokens, small radius, flat borders, system sans-serif).
- **Do** reserve magenta for a genuine second-harmonic moment (a gradient partner to cyan), never as a standalone color — this applies within the Neon Field Terminal; the Ready Room doesn't use magenta at all.
- **Do**, within the Neon Field Terminal, give physical/hardware-adjacent controls (nav tabs, status pills) chamfered corners and content containers (cards, inputs) small border-radius instead — never mix the two on one element. The Ready Room skips chamfer entirely; don't introduce it there.
- **Do** key any Neon Field Terminal glow/shadow to the element's own state color, not a neutral gray; key any Ready Room border-hover state to `var(--accent-green)`, `var(--danger)`, `var(--warning)`, or `var(--info)` from `theme.css`, not a new one-off hex.
- **Do** treat the emergency-stop control as visually distinct from every other button: it's the only one allowed a continuous alarm animation.
- **Do** give every "not configured", "not wired", "no read-back", "unavailable" and "unknown" its own legible treatment and a plain sentence about what is missing; a reading that is not there is "not reported", never 0, and never a green tick.

### Don't:
- **Don't** build a new view in the plain white Bootstrap-admin style (`var(--card-bg,#fff)`, `0 1px 3px` shadow, pill badges) — that pocket existed in AI Control, Tractor Control, and Telemetry until this pass retheme all three onto the two sanctioned dialects; there's no longer a live example of it anywhere in the app, and it was never a third sanctioned language.
- **Don't** hard-code a hex colour, a glow alpha or a duration in a view — add or reuse a token in `assets/theme.css`, so the Sunlight variant keeps working.
- **Don't** show an unknown state as "ok", or simulated data without the SIMULATED marker.
- **Don't** give a Neon Field Terminal card, button, or panel a plain neutral gray drop shadow — every elevated surface there glows in its own color instead. (The Ready Room has no glow rule to violate — its elevation language is flat borders by design, not an unfinished version of glow.)
- **Don't** add a static, non-animated focal element to a Neon Field Terminal screen that's otherwise full of ambient motion (grid pulse, scanline, breathing glows) — it will read as broken rather than calm. The Ready Room has no ambient motion to match in the first place.
- **Don't** hardcode a new status-color hex (a red, green, yellow, or blue) in a Ready Room file — `--danger`/`--warning`/`--info`/`--accent-green` already exist in `theme.css` for exactly this, and a fresh literal recreates the duplication this document was just corrected to stop.
