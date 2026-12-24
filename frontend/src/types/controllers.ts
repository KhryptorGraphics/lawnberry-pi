// Types and runtime guards for the dual-controller status API.
//
// The contract is plan/2026-11-22-alignment/05-controller-api.md (sections 3 to 6),
// confirmed read-only against backend/src/models/controller_link.py and
// backend/src/api/routers/controllers.py:
//   GET  /api/v2/controllers          -> ControllersStatus
//   POST /api/v2/controllers/rearm    -> ControllersStatus  (body {operator_confirmed: true})
//   WS   telemetry.controllers        -> `data` is exactly the GET body, once per second
//   GET  /api/v2/power/channels       -> PowerChannels
//
// The guards are structural: every documented field must be present with the
// documented JSON type, and extra fields are ignored (the backend is still
// gaining some). An enumerated string outside the documented set is NOT a
// shape error; the display layer (utils/controllerView.ts) gives it the
// "unknown" treatment, so a new backend value can never crash a page or look ok.
// tests/unit/controllersContract.spec.ts runs the document's own JSON examples
// through these guards so drift between the document and this file fails a test.

export type ControllerRole = 'primary' | 'backup'
export type PeerStatusValue = 'ok' | 'late' | 'lost' | 'not_configured'
export type HeartbeatStateValue = 'not_configured' | 'running' | 'simulated' | 'error'
export type FailoverStateValue =
  | 'not_configured'
  | 'boot_disarmed'
  | 'peer_validated'
  | 'run_authorized'
  | 'fault_latched'
export type MuxSourceValue = 'pi' | 'alta' | 'unknown' | 'not_wired'
export type RelayCommanded = 'on' | 'off' | 'unknown' | 'not_configured' | 'not_wired'
export type RelayContact = 'closed' | 'open' | 'no_readback' | 'not_wired'

export interface LocalController {
  role: ControllerRole | null
  name: string | null
  detail: string | null
  hostname: string | null
  board_model: string | null
  uptime_s: number
  version: string | null
  commit: string | null
  boot_id: string | null
}

export interface PeerController {
  role: ControllerRole | null
  name: string | null
  status: PeerStatusValue
  detail: string | null
  last_seen_age_ms: number | null
  missed_heartbeats: number | null
  received: number
  rejected: number
  sequence: number | null
  boot_id: string | null
  reported_state: FailoverStateValue | null
  reported_fault_bits: number | null
  hears_us: boolean | null
}

export interface HeartbeatLink {
  state: HeartbeatStateValue
  detail: string
  missing: string[]
  /** wifi-bench is a bench test over WiFi, not a designed controller link. */
  transport: 'halow' | 'ethernet' | 'wifi-bench' | null
  /** false = bench test (wifi-bench); null while no transport is chosen. Absent on an older backend. */
  designed_transport?: boolean | null
  local_address: string | null
  peer_address: string | null
  port: number | null
  protocol_version: number
  period_ms: number
  late_after_ms: number
  lost_after_ms: number
  sent: number
  last_sent_age_ms: number | null
  error: string | null
}

export interface Failover {
  state: FailoverStateValue
  since: string | null
  since_age_s: number | null
  reason: string | null
  rearm_required: boolean
  action_taken: 'none' | 'stopped' | 'stop_not_confirmed'
  detail: string
  documented_response: string[]
  needed_to_act: string[]
}

export interface ServoMux {
  source: MuxSourceValue
  detail: string
  simulated: boolean
}

export interface RelayState {
  commanded: RelayCommanded
  contact: RelayContact
  detail: string
}

export interface ControllerRelays {
  pto: RelayState
  engine_stop: RelayState
}

export interface HalowLink {
  /**
   * 'up' | 'degraded' | 'down' | 'unknown' from the backend's HaLow link service, or
   * 'unavailable' when nothing reports this link. Anything else is shown verbatim.
   */
  state: string
  interface: string | null
  associated: boolean | null
  /** SSID of the access point it is associated with. Optional: an older backend omits it. */
  ssid?: string | null
  /** BSSID (radio MAC) of that access point. Optional: an older backend omits it. */
  bssid?: string | null
  /** HALOW_EXPECTED_SSID; null = not configured (the SSID is not judged). Optional. */
  expected_ssid?: string | null
  /** Associated with the expected SSID; null = none expected, or not probed. Optional. */
  on_expected_ap?: boolean | null
  /** Answered the probe bound to the HaLow interface, i.e. over the radio. */
  peer_reachable: boolean | null
  /** HALOW_PEER_ADDR; null = not configured, nothing is probed. */
  peer_addr: string | null
  /**
   * Information only: the interface the routing table picks for peer_addr. Another uplink to
   * the same LAN never degrades the link. Optional: an older backend omits it.
   */
  route_dev?: string | null
  /**
   * The address behind the access point that a second probe asks, whether it answered over the
   * radio, and how many checks in a row it did not. null = not checked. Optional: an older
   * backend omits them.
   */
  beyond_addr?: string | null
  beyond_reachable?: boolean | null
  beyond_failures?: number | null
  rtt_ms: number | null
  consecutive_failures: number | null
  reconnect_attempts: number | null
  last_error: string | null
  last_change: string | null
  last_checked: string | null
  /** 'observe' | 'actuate'. Optional: a backend older than the HaLow wiring omits it. */
  recovery_mode?: string | null
  /** null = not yet determined. Optional: a backend older than the HaLow wiring omits it. */
  recovery_permitted?: boolean | null
}

export interface Halow {
  state: string
  detail: string
  links: { local: HalowLink; peer: HalowLink }
}

export interface ControllersStatus {
  timestamp: string
  source: 'hardware' | 'simulated'
  simulated: boolean
  /** 'stop': a lost peer stops the mower. 'observe': it is only reported. */
  authority: 'observe' | 'stop'
  estop_latched: boolean
  local: LocalController
  peer: PeerController
  heartbeat: HeartbeatLink
  failover: Failover
  mux: ServoMux
  relays: { local: ControllerRelays; peer: ControllerRelays }
  halow: Halow
}

export type PowerChannelState = 'real' | 'simulated' | 'unavailable' | 'unused'

export interface PowerChannel {
  channel: number
  role: 'battery' | 'unused'
  state: PowerChannelState
  voltage_v: number | null
  current_a: number | null
  power_w: number | null
  age_s: number | null
  detail: string | null
}

export interface PowerChannels {
  timestamp: string
  sensor: 'ina3221'
  simulated: boolean
  channels: PowerChannel[]
}

// --- guards ---------------------------------------------------------------

/** A field check; `optional` checks also pass when the field is absent. */
type Check = ((v: unknown) => boolean) & { optional?: true }
type Shape = Record<string, Check>

const optional = (check: Check): Check =>
  Object.assign((v: unknown) => check(v), { optional: true as const })

const isRec = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v)
const str: Check = (v) => typeof v === 'string'
const strN: Check = (v) => v === null || typeof v === 'string'
const num: Check = (v) => typeof v === 'number' && Number.isFinite(v)
const numN: Check = (v) => v === null || num(v)
const int: Check = (v) => typeof v === 'number' && Number.isInteger(v)
const intN: Check = (v) => v === null || int(v)
const bool: Check = (v) => typeof v === 'boolean'
const boolN: Check = (v) => v === null || typeof v === 'boolean'
const strList: Check = (v) => Array.isArray(v) && v.every((x) => typeof x === 'string')

const LOCAL: Shape = {
  role: strN,
  name: strN,
  detail: strN,
  hostname: strN,
  board_model: strN,
  uptime_s: num,
  version: strN,
  commit: strN,
  boot_id: strN,
}
const PEER: Shape = {
  role: strN,
  name: strN,
  status: str,
  detail: strN,
  last_seen_age_ms: intN,
  missed_heartbeats: intN,
  received: int,
  rejected: int,
  sequence: intN,
  boot_id: strN,
  reported_state: strN,
  reported_fault_bits: intN,
  hears_us: boolN,
}
const HEARTBEAT: Shape = {
  state: str,
  detail: str,
  missing: strList,
  transport: strN,
  designed_transport: boolN,
  local_address: strN,
  peer_address: strN,
  port: intN,
  protocol_version: int,
  period_ms: int,
  late_after_ms: int,
  lost_after_ms: int,
  sent: int,
  last_sent_age_ms: intN,
  error: strN,
}
const FAILOVER: Shape = {
  state: str,
  since: strN,
  since_age_s: numN,
  reason: strN,
  rearm_required: bool,
  action_taken: str,
  detail: str,
  documented_response: strList,
  needed_to_act: strList,
}
const MUX: Shape = { source: str, detail: str, simulated: bool }
const RELAY: Shape = { commanded: str, contact: str, detail: str }
const HALOW_LINK: Shape = {
  state: str,
  interface: strN,
  associated: boolN,
  ssid: optional(strN),
  bssid: optional(strN),
  expected_ssid: optional(strN),
  on_expected_ap: optional(boolN),
  peer_reachable: boolN,
  peer_addr: strN,
  route_dev: optional(strN),
  beyond_addr: optional(strN),
  beyond_reachable: optional(boolN),
  beyond_failures: optional(intN),
  rtt_ms: numN,
  consecutive_failures: intN,
  reconnect_attempts: intN,
  last_error: strN,
  last_change: strN,
  last_checked: strN,
  recovery_mode: optional(strN),
  recovery_permitted: optional(boolN),
}
const POWER_CHANNEL: Shape = {
  channel: int,
  role: str,
  state: str,
  voltage_v: numN,
  current_a: numN,
  power_w: numN,
  age_s: numN,
  detail: strN,
}

type Tree = { [key: string]: Check | Tree }

const STATUS_TREE: Tree = {
  timestamp: str,
  source: str,
  simulated: bool,
  authority: str,
  estop_latched: bool,
  local: LOCAL,
  peer: PEER,
  heartbeat: HEARTBEAT,
  failover: FAILOVER,
  mux: MUX,
  relays: {
    local: { pto: RELAY, engine_stop: RELAY },
    peer: { pto: RELAY, engine_stop: RELAY },
  },
  halow: { state: str, detail: str, links: { local: HALOW_LINK, peer: HALOW_LINK } },
}

const POWER_TREE: Tree = { timestamp: str, sensor: str, simulated: bool }

function checkTree(path: string, value: unknown, tree: Tree): string | null {
  if (!isRec(value)) return `${path} is missing or not an object`
  for (const [key, rule] of Object.entries(tree)) {
    if (!(key in value)) {
      if (typeof rule === 'function' && rule.optional) continue
      return `${path}.${key} is missing`
    }
    if (typeof rule === 'function') {
      if (!rule(value[key])) return `${path}.${key} has an unexpected type`
    } else {
      const problem = checkTree(`${path}.${key}`, value[key], rule)
      if (problem) return problem
    }
  }
  return null
}

function extraKeys(path: string, value: unknown, tree: Tree): string[] {
  if (!isRec(value)) return []
  const extra: string[] = []
  for (const key of Object.keys(value)) {
    const rule = tree[key]
    if (rule === undefined) extra.push(`${path}.${key}`)
    else if (typeof rule !== 'function')
      extra.push(...extraKeys(`${path}.${key}`, value[key], rule))
  }
  return extra
}

/** The first thing wrong with a controllers payload, or null when it is valid. */
export function controllersProblem(x: unknown): string | null {
  if (!isRec(x)) return 'the response is not a JSON object'
  return checkTree('response', x, STATUS_TREE)
}

export function isControllersStatus(x: unknown): x is ControllersStatus {
  return controllersProblem(x) === null
}

/**
 * Fields in a payload that these types do not know. Never an error at runtime
 * (the backend may add fields); the contract test asserts the document's own
 * examples have none, so a field added to the document must be added here too.
 */
export function unknownControllerFields(x: unknown): string[] {
  return extraKeys('response', x, STATUS_TREE)
}

/** The first thing wrong with a power-channels payload, or null when it is valid. */
export function powerChannelsProblem(x: unknown): string | null {
  const top = checkTree('response', x, POWER_TREE)
  if (top) return top
  const channels = (x as Record<string, unknown>).channels
  if (!Array.isArray(channels)) return 'channels is missing or not a list'
  for (let i = 0; i < channels.length; i += 1) {
    const problem = checkTree(`channels[${i}]`, channels[i], POWER_CHANNEL)
    if (problem) return problem
  }
  return null
}

export function isPowerChannels(x: unknown): x is PowerChannels {
  return powerChannelsProblem(x) === null
}

export function unknownPowerFields(x: unknown): string[] {
  const extra = extraKeys('response', x, { ...POWER_TREE, channels: str })
  const channels = isRec(x) && Array.isArray(x.channels) ? x.channels : []
  channels.forEach((c, i) => extra.push(...extraKeys(`channels[${i}]`, c, POWER_CHANNEL)))
  return extra
}
