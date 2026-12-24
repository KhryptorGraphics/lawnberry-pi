import type {
  ControllerRole,
  ControllersStatus,
  FailoverStateValue,
  HalowLink,
  MuxSourceValue,
  PeerStatusValue,
  PowerChannel,
  RelayCommanded,
  RelayContact,
} from '@/types/controllers'

/**
 * Words and tones for the controller-link payload. Pure functions, so the
 * state matrix (ok, late, lost, latched, not configured, simulated, stale) is
 * testable without mounting anything.
 *
 * Rules that shape every function here (05-controller-api.md, section 2):
 *   - A missing value is a named state, never a number: null shows as "not
 *     reported", not 0.
 *   - peer.status is the backend's reading. The age it reports is as of the
 *     report, so it is never aged forward on the client (the topic is 5 Hz,
 *     the thresholds are 400 and 600 ms: an aged value would read "lost"
 *     between two healthy reports).
 *   - A latch stays while the peer is back: both facts are shown, never one.
 *   - An enumerated value this file does not know gets the unknown tone.
 */

export type Tone = 'ok' | 'warn' | 'fault' | 'unknown' | 'sim' | 'signal'

/** The controllers topic is 5 Hz (R1); silence for longer than this is stale. */
export const CONTROLLERS_STALE_MS = 3000
/** 05-controller-api.md section 6: a power reading older than a few seconds is stale. */
export const POWER_STALE_S = 5

export interface Badge {
  tone: Tone
  text: string
  /** Shorter wording for the 360 px status bar. */
  short: string
}

const badge = (tone: Tone, text: string, short = text): Badge => ({ tone, text, short })

// --- link summary (status bar + page headline) ------------------------------

export type LinkSummaryId =
  | 'no-data'
  | 'request-failed'
  | 'bad-response'
  | 'latched'
  | 'lost'
  | 'heartbeat-error'
  | 'late'
  | 'stale'
  | 'not-configured'
  | 'ok'
  | 'unknown'

export interface LinkSummary extends Badge {
  id: LinkSummaryId
  /** The data behind this summary has stopped arriving. */
  stale: boolean
  simulated: boolean
}

export type LoadProblem = 'none' | 'request-failed' | 'bad-response'

export interface LinkSummaryInput {
  status: ControllersStatus | null
  stale: boolean
  problem: LoadProblem
}

/**
 * One pill's worth of truth. Precedence: latched, lost, heartbeat error, late,
 * stale, not configured, ok. A fault is never hidden behind "stale" (it keeps
 * its tone and carries `stale: true`); an ok or late reading that has stopped
 * arriving becomes "Stale", because it can no longer be called ok.
 */
export function summariseLink({ status, stale, problem }: LinkSummaryInput): LinkSummary {
  if (!status) {
    if (problem === 'request-failed') {
      return {
        id: 'request-failed',
        ...badge('unknown', 'Unknown', 'Unknown'),
        stale: true,
        simulated: false,
      }
    }
    if (problem === 'bad-response') {
      return {
        id: 'bad-response',
        ...badge('unknown', 'Bad data', 'Bad data'),
        stale: true,
        simulated: false,
      }
    }
    return {
      id: 'no-data',
      ...badge('unknown', 'No data', 'No data'),
      stale: true,
      simulated: false,
    }
  }
  const simulated = status.simulated === true
  const make = (id: LinkSummaryId, b: Badge): LinkSummary => ({
    id,
    ...b,
    text: simulated && b.tone !== 'sim' ? `${b.text} (sim)` : b.text,
    stale,
    simulated,
  })

  if (status.failover.state === 'fault_latched')
    return make('latched', badge('fault', 'Fault latched', 'Latched'))
  if (status.peer.status === 'lost') return make('lost', badge('fault', 'Peer lost', 'Lost'))
  if (status.heartbeat.state === 'error')
    return make('heartbeat-error', badge('fault', 'Link error', 'Error'))
  if (stale) return make('stale', badge('warn', 'Stale', 'Stale'))
  if (status.peer.status === 'late') return make('late', badge('warn', 'Peer late', 'Late'))
  if (status.peer.status === 'not_configured' || status.heartbeat.state === 'not_configured') {
    return make('not-configured', badge('unknown', 'Not configured', 'Not set'))
  }
  if (status.peer.status === 'ok') {
    return simulated
      ? make('ok', badge('sim', 'Simulated ok', 'Sim ok'))
      : make('ok', badge('ok', 'Peer ok', 'OK'))
  }
  return make('unknown', badge('unknown', 'Unknown', 'Unknown'))
}

// --- peer / heartbeat ---------------------------------------------------------

export function peerBadge(status: PeerStatusValue | string): Badge {
  switch (status) {
    case 'ok':
      return badge('ok', 'OK')
    case 'late':
      return badge('warn', 'Late')
    case 'lost':
      return badge('fault', 'Lost')
    case 'not_configured':
      return badge('unknown', 'Not configured', 'Not set')
    default:
      return badge('unknown', 'Unknown')
  }
}

export function heartbeatBadge(state: string): Badge {
  switch (state) {
    case 'running':
      return badge('ok', 'Running')
    case 'simulated':
      return badge('sim', 'Simulated')
    case 'error':
      return badge('fault', 'Error')
    case 'not_configured':
      return badge('unknown', 'Not configured', 'Not set')
    default:
      return badge('unknown', 'Unknown')
  }
}

/** Reported age as of the report. null is "none received", never 0. */
export function reportedAgeText(ms: number | null): string {
  return ms === null ? 'none received' : `${ms} ms`
}

// --- failover state machine ----------------------------------------------------

export function failoverBadge(state: FailoverStateValue | string): Badge {
  switch (state) {
    case 'boot_disarmed':
      return badge('warn', 'Boot disarmed')
    case 'peer_validated':
      return badge('ok', 'Peer validated')
    case 'run_authorized':
      return badge('ok', 'Run authorised')
    case 'fault_latched':
      return badge('fault', 'Fault latched')
    case 'not_configured':
      return badge('unknown', 'Not running', 'Not running')
    default:
      return badge('unknown', 'Unknown')
  }
}

export function failoverWords(state: FailoverStateValue | string): string {
  switch (state) {
    case 'not_configured':
      return 'The state machine is not running: no heartbeat is configured.'
    case 'boot_disarmed':
      return 'Started. Waiting for a two-way heartbeat with the peer. A peer that was never heard does not latch a fault.'
    case 'peer_validated':
      return 'The peer is heard and has heard this controller back. Traffic flows both ways.'
    case 'run_authorized':
      return 'Run authority is granted. The backend says this is never produced in this phase.'
    case 'fault_latched':
      return 'This backend keeps the latch, also over a restart. It stays when the peer returns and clears only on a deliberate re-arm.'
    default:
      return 'The backend reported a state this page does not know.'
  }
}

export function latchReasonWords(reason: string | null): string | null {
  if (reason === null) return null
  switch (reason) {
    case 'peer_timeout':
      return 'The peer went silent for longer than the lost threshold after it had been heard.'
    case 'peer_reported_fault':
      return 'The peer reported a fault latch of its own. It latches when it loses this controller, so a restart of this backend ends here too.'
    case 'peer_session_changed':
      return 'The peer restarted. A restart counts as a loss, however short it was.'
    default:
      return reason
  }
}

// --- controller identity -------------------------------------------------------

export function roleLabel(role: ControllerRole | string | null): string {
  if (role === 'primary') return 'Primary'
  if (role === 'backup') return 'Backup'
  return 'Role not set'
}

/** The hardware the design assigns to each role (PRODUCT.md): Pi 5 primary, Libre Alta backup. */
export function roleHardware(role: ControllerRole | string | null): string | null {
  if (role === 'primary') return 'Raspberry Pi 5'
  if (role === 'backup') return 'Libre Alta'
  return null
}

export interface ControllerSlot {
  /** 'local' is the controller this backend runs on. */
  side: 'local' | 'peer'
  role: ControllerRole | null
  title: string
}

/**
 * Pi 5 (primary) on the left, Libre Alta (backup) on the right, whichever one
 * this backend is. With no local role the page cannot tell, so it says so and
 * keeps "this backend" first instead of guessing.
 */
export function controllerSlots(status: ControllersStatus): [ControllerSlot, ControllerSlot] {
  const role = status.local.role
  const mk = (side: 'local' | 'peer'): ControllerSlot => {
    const r = side === 'local' ? role : status.peer.role
    const name = (side === 'local' ? status.local.name : status.peer.name) || null
    const hw = roleHardware(r)
    const title = name ?? hw ?? (side === 'local' ? 'This backend' : 'The other controller')
    return { side, role: r, title }
  }
  if (role === 'backup') return [mk('peer'), mk('local')]
  return [mk('local'), mk('peer')]
}

// --- multiplexer ---------------------------------------------------------------

export function muxBadge(source: MuxSourceValue | string, simulated: boolean): Badge {
  const sim = simulated ? ' (simulated)' : ''
  switch (source) {
    case 'pi':
      return simulated
        ? badge('sim', 'Pi 5 (simulated)', 'Pi 5 sim')
        : badge('signal', 'Pi 5', 'Pi 5')
    case 'alta':
      return simulated
        ? badge('sim', 'Libre Alta (simulated)', 'Alta sim')
        : badge('warn', 'Libre Alta', 'Alta')
    case 'unknown':
      return badge('unknown', `Unknown${sim}`, 'Unknown')
    case 'not_wired':
      return badge('unknown', 'Not wired', 'Not wired')
    default:
      return badge('unknown', 'Unknown')
  }
}

// --- relays --------------------------------------------------------------------

export function relayCommandedBadge(v: RelayCommanded | string): Badge {
  switch (v) {
    case 'on':
      return badge('warn', 'Commanded ON')
    case 'off':
      return badge('signal', 'Commanded OFF')
    case 'unknown':
      return badge('unknown', 'Command unknown')
    case 'not_configured':
      return badge('unknown', 'Not configured')
    case 'not_wired':
      return badge('unknown', 'Not wired')
    default:
      return badge('unknown', 'Unknown')
  }
}

export function relayContactBadge(v: RelayContact | string): Badge {
  switch (v) {
    case 'closed':
      return badge('warn', 'Contact closed')
    case 'open':
      return badge('signal', 'Contact open')
    case 'no_readback':
      return badge('unknown', 'No read-back')
    case 'not_wired':
      return badge('unknown', 'Not wired')
    default:
      return badge('unknown', 'Unknown')
  }
}

// --- HaLow ---------------------------------------------------------------------

export interface HalowView extends Badge {
  /** The state string is one the contract documents (05-controller-api.md, HaLow states). */
  documented: boolean
}

/**
 * The contract documents unavailable, up, degraded, down and unknown (filled from the
 * HaLow link service). "Up" is trusted only when the link's own fields agree. Any other
 * string is shown verbatim in the unknown treatment.
 */
export function halowBadge(link: HalowLink): HalowView {
  const s = link.state
  switch (s) {
    case 'unavailable':
      return { ...badge('unknown', 'Unavailable'), documented: true }
    case 'up':
      return link.associated === true && link.peer_reachable === true
        ? { ...badge('ok', 'Up'), documented: true }
        : { ...badge('warn', 'Reports up, not confirmed'), documented: true }
    case 'degraded':
      return { ...badge('warn', 'Degraded'), documented: true }
    case 'down':
      return { ...badge('fault', 'Down'), documented: true }
    case 'unknown':
      return { ...badge('unknown', 'Unknown'), documented: true }
    default:
      return { ...badge('unknown', s === '' ? 'Unknown' : s), documented: false }
  }
}

export function yesNoUnknown(v: boolean | null): string {
  return v === null ? 'not reported' : v ? 'yes' : 'no'
}

// --- power -------------------------------------------------------------------

export interface PowerChannelView extends Badge {
  stale: boolean
  /** Seconds since the driver read the bus, as of now (report age plus time since receipt). */
  ageS: number | null
}

/**
 * `receivedAgeS` is how long ago this page received the report. The channel's
 * own `age_s` was true at that moment, so the two add up: unlike the peer heartbeat
 * age, this one is a plain elapsed time, not a threshold on a heartbeat.
 */
export function powerChannelView(
  channel: PowerChannel,
  receivedAgeS: number,
  simulatedReport: boolean
): PowerChannelView {
  const ageS = channel.age_s === null ? null : channel.age_s + Math.max(0, receivedAgeS)
  const isStale = ageS !== null && ageS > POWER_STALE_S
  switch (channel.state) {
    case 'unused':
      return { ...badge('unknown', 'Not wired'), stale: false, ageS: null }
    case 'unavailable':
      return { ...badge('unknown', 'Unavailable'), stale: true, ageS }
    case 'simulated':
      return { ...badge('sim', isStale ? 'Simulated, stale' : 'Simulated'), stale: isStale, ageS }
    case 'real':
      if (simulatedReport) return { ...badge('sim', 'Simulated'), stale: isStale, ageS }
      return isStale
        ? { ...badge('warn', 'Stale'), stale: true, ageS }
        : { ...badge('ok', 'Live'), stale: false, ageS }
    default:
      return { ...badge('unknown', 'Unknown'), stale: true, ageS }
  }
}

export function formatNumber(v: number | null, digits: number, unit: string): string {
  return v === null ? 'not reported' : `${v.toFixed(digits)} ${unit}`
}
