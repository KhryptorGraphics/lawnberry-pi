import type { TractorInterlockItem, TractorState } from '@/types/control'

/**
 * Which interlocks stand between the operator and each action, in plain words.
 *
 * The backend reports only ONE string (`interlock_reason`, the last refusal)
 * and refuses with the FIRST failing check. This list is derived on the client
 * from the same state fields, in the same terms as tractor_service.py's
 * `_crank_blocker` / `engage_blade`, so every row that is not met is shown, not
 * just the first. It is display only: the backend stays the authority, and a
 * command is never blocked from here without the reason being on screen.
 *
 * ponytail: derived, not reported. Replace with a backend `interlocks` list
 * when one exists; config can relax a rule (require_*_to_start) that this
 * list still shows as unmet.
 */

/** Same deadband the backend uses for "neutral" (LEVER_NEUTRAL_EPS). */
export const LEVER_NEUTRAL_EPS = 0.05

export type Blocks = 'start' | 'blade' | 'drive' | 'clear' | 'authorize'

export interface InterlockRow {
  /** Client-derived rows use the names below; the backend's own list uses its ids (platform_enabled, estop_clear ...). */
  id: string
  /** The condition, worded so that "met" is the good state. */
  label: string
  /** true met, false NOT met (blocking), null not known yet. */
  ok: boolean | null
  /**
   * The backend's `inactive`: the protection is not working or is switched off in
   * config, so it gates nothing. `ok` is null for it, but it is NOT "unknown": it is
   * a known state that is a warning, not a pass.
   */
  inactive?: boolean
  /** What an unmet row stops. */
  blocks: Blocks[]
  /** One sentence for the operator; empty while the row is met. */
  why: string
  /** The same thing in a few words, for places that already have the context (next to a control). */
  short: string
}

export interface SafetyChainState {
  /** GET /status safety_status.tilt_detected; null until read. */
  tilt: boolean | null
  /** GET /status safety_status.obstacle_detected; null until read. */
  obstacle: boolean | null
}

function leverWords(side: string, v: number): string {
  if (v > LEVER_NEUTRAL_EPS) return `${side} lever is forward (${v.toFixed(2)})`
  if (v < -LEVER_NEUTRAL_EPS) return `${side} lever is back (${v.toFixed(2)})`
  return ''
}

export function deriveInterlocks(
  state: TractorState | null,
  safety: SafetyChainState = { tilt: null, obstacle: null }
): InterlockRow[] {
  const known = state !== null
  const s = state as TractorState
  const off = (ok: boolean) => (known ? ok : null)

  const leverBits = known
    ? [leverWords('Left', s.left_lever), leverWords('Right', s.right_lever)].filter(Boolean)
    : []

  return [
    {
      id: 'platform',
      label: 'Tractor enabled in config',
      ok: off(s?.enabled === true),
      blocks: ['start', 'blade', 'drive'],
      why: 'The tractor is disabled in config/tractor.yaml (enabled: false). The backend refuses every command except stop and release. Set enabled: true and restart the backend.',
      short: 'Set enabled: true in config/tractor.yaml and restart the backend.',
    },
    {
      id: 'estop',
      label: 'E-stop clear',
      ok: off(!s?.emergency_stop_active),
      blocks: ['start', 'blade', 'drive'],
      why: 'The E-stop is latched. Nothing moves until it is cleared from the bar at the bottom of the screen.',
      short: 'Clear it from the bar at the bottom.',
    },
    {
      id: 'authorised',
      label: 'Motors authorised',
      ok: off(s?.authorized === true),
      blocks: ['start', 'blade', 'drive'],
      why: 'Not authorised. Press Authorise. An E-stop or Revoke removes authorisation.',
      short: 'Press Authorise.',
    },
    {
      id: 'levers-neutral',
      label: 'Both drive levers neutral',
      ok: off(leverBits.length === 0),
      blocks: ['start'],
      why: `${leverBits.join(' and ')}. The engine cannot be cranked until both levers are neutral.`,
      short: `${leverBits.join(' and ')}.`,
    },
    {
      id: 'blade-off',
      label: 'Blade (PTO) off',
      ok: off(!s?.blade_engaged),
      blocks: ['start'],
      why: 'The blade is engaged. Disengage it before cranking.',
      short: 'Disengage it first.',
    },
    {
      id: 'engine-running',
      label: 'Engine marked running',
      ok: off(s?.engine_running === true),
      blocks: ['blade'],
      why: 'The engine is not marked running, so the blade cannot be engaged. (There is no engine-run sensor: the mark comes from releasing the starter.)',
      short: 'The engine is not marked running. Crank it first.',
    },
    {
      id: 'not-reversing',
      label: 'Not reversing',
      ok: off(!s?.reversing),
      blocks: ['blade'],
      why: 'Both levers are back (reverse). The blade cannot engage in reverse and drops if it is on.',
      short: 'Both levers are back (reverse). Bring one forward.',
    },
    {
      id: 'tilt',
      label: 'Tilt within limit',
      ok: safety.tilt === null ? null : !safety.tilt,
      blocks: ['clear'],
      why: 'The tilt limit is exceeded and has latched the E-stop. Bring the machine level; the latch cannot be cleared while this is active.',
      short: 'Bring the machine level.',
    },
    {
      id: 'obstacle',
      label: 'No obstacle detected',
      ok: safety.obstacle === null ? null : !safety.obstacle,
      blocks: ['clear'],
      why: 'An obstacle is detected and has latched the E-stop. Move it clear; the latch cannot be cleared while this is active.',
      short: 'Move it clear.',
    },
  ]
}

const BACKEND_BLOCKS: Record<string, Blocks> = {
  levers: 'drive',
  throttle: 'drive',
  blade_on: 'blade',
  starter: 'start',
  clear_emergency: 'clear',
  authorize: 'authorize',
}

/**
 * The backend's authoritative list (TractorState.interlocks), as rows. It is
 * evaluated by the code that refuses the commands, so it replaces the derived
 * list whenever it is present. `inactive` stays its own state.
 */
export function interlocksFromBackend(items: TractorInterlockItem[]): InterlockRow[] {
  return items.map((item) => {
    const blocks = [...new Set(item.blocks.map((b) => BACKEND_BLOCKS[b]).filter((b): b is Blocks => !!b))]
    return {
      id: item.id,
      label: item.label,
      ok: item.state === 'met' ? true : item.state === 'unmet' ? false : null,
      inactive: item.state === 'inactive',
      blocks,
      why: item.detail,
      short: item.detail,
    }
  })
}

export function unmet(rows: InterlockRow[], blocks: Blocks): InterlockRow[] {
  return rows.filter((r) => r.ok === false && r.blocks.includes(blocks))
}

/** The names the backend uses in a 409 clear refusal, in words. */
export const CLEAR_BLOCKER_WORDS: Record<string, string> = {
  tilt_detected: 'the tilt limit is exceeded (bring the machine level)',
  obstacle_detected: 'an obstacle is detected (move it clear)',
  interlock_state_unavailable:
    'the interlock state could not be read (the backend refuses to guess)',
}
