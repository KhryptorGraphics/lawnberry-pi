// The settings rules of backend/src/api/routers/settings.py and backend/src/nav/gps_degradation.py,
// for the Playwright mock: GET/PUT /settings/gps-policy, GET /settings/schema, and the field
// validation every settings PUT runs (exported for the system/security/remote-access/maps
// handlers in mock-backend.ts). Messages are the backend's, word for word.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

interface FieldSpec {
  key: string
  type: 'enum' | 'boolean' | 'string' | 'string_or_null' | 'integer' | 'number'
  applies: 'immediately' | 'on_restart' | 'stored_only'
  applies_detail: string
  choices?: Array<string | { value: string; deprecated?: boolean; note?: string }>
  unsupported?: string
  min?: number
  max?: number
  unit?: string
  default?: unknown
}

const f = (
  key: string,
  type: FieldSpec['type'],
  applies: FieldSpec['applies'],
  applies_detail: string,
  extra: Partial<FieldSpec> = {}
): FieldSpec => ({ key, type, applies, applies_detail, ...extra })

/** Python's str() of a float: 50.0 -> "50.0", 0.05 -> "0.05". */
const pyFloat = (n: number) => (Number.isInteger(n) ? `${n}.0` : String(n))

const NOT_READ = 'Stored and shown on Settings; nothing in the backend or dashboard acts on it.'

const SYSTEM: FieldSpec[] = [
  f(
    'profile_version',
    'string',
    'immediately',
    'PUT /settings compares it with the profile_version it receives (put_settings).'
  ),
  f(
    'telemetry.cadence_hz',
    'integer',
    'stored_only',
    'Shown read-only in SettingsView.vue (profile.telemetry.cadence_hz). The live rate is websocket_hub.telemetry_cadence_hz, changed only by WebSocketHub.set_cadence.',
    { min: 1, max: 10, unit: 'Hz' }
  ),
  f(
    'telemetry.latency_targets.pi5_ms',
    'integer',
    'stored_only',
    'Only PUT /settings checks it against its 250 ms guardrail; shown in SettingsView.vue.',
    { min: 1, max: 250, unit: 'ms' }
  ),
  f(
    'telemetry.latency_targets.pi4b_ms',
    'integer',
    'stored_only',
    'Only PUT /settings checks it against its 350 ms guardrail; shown in SettingsView.vue.',
    { min: 1, max: 350, unit: 'ms' }
  ),
  f('network.hostname', 'string', 'stored_only', NOT_READ),
  f(
    'network.backend_port',
    'integer',
    'stored_only',
    'Does not move the server: the port comes from BACKEND_PORT / the uvicorn command line.',
    { min: 1, max: 65535 }
  ),
  f('hardware.platform', 'string', 'stored_only', NOT_READ),
  f('hardware.ai_accelerator', 'string', 'stored_only', NOT_READ),
  f('ai_acceleration', 'string', 'stored_only', NOT_READ),
  f(
    'simulation_mode',
    'boolean',
    'stored_only',
    'Does not switch simulation: SIM_MODE is read from the environment at startup. This value only echoes the environment when the profile was first created.'
  ),
  f(
    'ui.unit_system',
    'enum',
    'immediately',
    'frontend/src/stores/preferences.ts (extractUnitFromSettings) reads ui.unit_system from GET /settings when App.vue and DashboardView.vue call syncWithServer(); SettingsView.vue applies it as soon as the selector changes.',
    { choices: ['metric', 'imperial'] }
  ),
]

const SECURITY: FieldSpec[] = [
  f(
    'level',
    'enum',
    'immediately',
    'get_security_level() (settings.py) reads the store on every call; the login handler in api/routers/auth.py calls it on each login to pick the sign-in method.',
    {
      choices: ['cloudflare_tunnel_auth', 'google_auth', 'password_only', 'password_totp'],
      unsupported: 'Unsupported security level: {value}',
      default: 'password_only',
    }
  ),
]

const MAPS_READERS =
  'frontend/src/components/mission/MissionMap.vue (loadMapsSettings) and frontend/src/views/MapsView.vue (loadSettings) read GET /settings/maps each time the view opens; no restart.'
const MAPS: FieldSpec[] = [
  f('provider', 'enum', 'immediately', MAPS_READERS, {
    choices: [
      { value: 'osm' },
      {
        value: 'google',
        deprecated: true,
        note: 'Not used: the dashboard only loads open imagery.',
      },
    ],
    unsupported: 'Unsupported map provider: {value}',
    default: 'osm',
  }),
  f(
    'style',
    'enum',
    'immediately',
    `${MAPS_READERS} Open imagery picks its tiles from it (getOsmTileLayer).`,
    {
      choices: ['satellite', 'standard', 'terrain', 'hybrid'],
      default: 'satellite',
    }
  ),
  f(
    'bypass_external',
    'boolean',
    'stored_only',
    'Nothing reads it (no reader in backend/src or frontend/src).',
    { default: false }
  ),
  f(
    'api_key',
    'string_or_null',
    'stored_only',
    'Only the deprecated Google provider path uses it (MissionMap.vue loadGoogleMapsApi); open imagery needs no key. Never returned: GET answers {"configured": bool, "hint": last 4 characters or null}; a write that omits it, or sends null, "" or that object, keeps the stored key; {"clear": true} removes it.',
    { default: null }
  ),
]

const REMOTE_DETAIL =
  'Nothing reads this store: services/remote_access_service.py and cli/remote_access_daemon.py use config/remote_access.json (REMOTE_ACCESS_CONFIG_PATH), so saving here does not start or stop a tunnel.'
const REMOTE: FieldSpec[] = [
  f('enabled', 'boolean', 'stored_only', REMOTE_DETAIL, { default: false }),
  f('provider', 'enum', 'stored_only', REMOTE_DETAIL, {
    choices: ['cloudflare', 'custom', 'disabled', 'ngrok'],
    unsupported: 'Unsupported remote access provider: {value}',
    default: 'disabled',
  }),
]

// nav/gps_degradation.py GPS_POLICY_LIMITS: max_accuracy_m is capped at 2 m (nav/fix_limits.py).
export const GPS_POLICY_LIMITS = {
  max_accuracy_m: { min: 0.05, max: 2.0, default: 2.0, unit: 'm' },
  max_fix_age_s: { min: 1.0, max: 120.0, default: 10.0, unit: 's' },
} as const
type GpsNumberKey = keyof typeof GPS_POLICY_LIMITS

// settings.py _GPS_DETAIL and _GPS_EFFECT, verbatim.
const GPS_DETAIL =
  'Two readers, neither needs a restart. The mission fix gate (nav/fix_limits.py FixLimitsCache, consulted on every drive tick by services/navigation_fix.py) reads gps_policy_v2.json at most once a second: a saved, enabled policy sets its accuracy limit and its hold before the pause; off, or never saved, the gate uses config/limits.yaml (position_max_accuracy_m, sensor_loss_grace_s). The GPS-loss monitor (nav/gps_degradation.py) re-reads it on every tick, about once a second.'
const GPS: FieldSpec[] = [
  f('max_accuracy_m', 'number', 'immediately', GPS_DETAIL, {
    unit: 'm',
    min: 0.05,
    max: 2.0,
    default: 2.0,
  }),
  f(
    'max_fix_age_s',
    'number',
    'immediately',
    `${GPS_DETAIL} In the fix gate it is how long a lost or degraded position holds the levers at neutral before the mission pauses (time lost inside the sliding window adds up). The monitor compares it with the age of RobotState.last_updated, not of a GPS fix.`,
    { unit: 's', min: 1.0, max: 120.0, default: 10.0 }
  ),
  f('enabled', 'boolean', 'immediately', GPS_DETAIL, { default: true }),
]

const GPS_EFFECT =
  'A saved, enabled policy is the mission fix gate: a position worse than max_accuracy_m holds the levers neutral and pauses the mission after max_fix_age_s; resume is explicit. It also sets the label the monitor reports. The policy can only tighten the gate: driving itself always needs an RTK fix (fixed, or float if config/limits.yaml autonomy_min_fix allows it), whatever accuracy another fix type reports, and max_accuracy_m cannot be set above 2 m (a larger saved value is read as 2 m).'

export type SettingsGroup = 'system' | 'security' | 'remote_access' | 'maps'
const FIELDS: Record<SettingsGroup, FieldSpec[]> = {
  system: SYSTEM,
  security: SECURITY,
  remote_access: REMOTE,
  maps: MAPS,
}

export interface FieldError {
  field: string
  message: string
}
export interface Rejection {
  detail: string
  errors: FieldError[]
}

const choiceValues = (s: FieldSpec) =>
  (s.choices ?? []).map((c) => (typeof c === 'string' ? c : c.value))

/** settings.py _problem(): why `value` is not acceptable for `spec` (null when it is). */
function problem(spec: FieldSpec, value: unknown): string | null {
  const { type, key } = spec
  if (type === 'enum') {
    if (typeof value === 'string' && choiceValues(spec).includes(value)) return null
    if (spec.unsupported) return spec.unsupported.replace('{value}', String(value))
    return `${key} must be one of: ${choiceValues(spec).join(', ')}.`
  }
  if (type === 'boolean') return typeof value === 'boolean' ? null : `${key} must be true or false.`
  if (type === 'string') return typeof value === 'string' ? null : `${key} must be text.`
  if (type === 'string_or_null')
    return value === null || typeof value === 'string' ? null : `${key} must be text or null.`
  const isNum = typeof value === 'number' && Number.isFinite(value)
  const isInt = isNum && Number.isInteger(value)
  const bounds = spec.min !== undefined ? ` from ${spec.min} to ${spec.max}` : ''
  const what = type === 'integer' ? 'an integer' : 'a number'
  if ((type === 'integer' && !isInt) || (type === 'number' && !isNum))
    return `${key} must be ${what}${bounds}.`
  const n = value as number
  if ((spec.min !== undefined && n < spec.min) || (spec.max !== undefined && n > spec.max))
    return `${key} must be ${what}${bounds}.`
  return null
}

const isObject = (v: unknown): v is Record<string, unknown> =>
  !!v && typeof v === 'object' && !Array.isArray(v)

/**
 * settings.py _json_object() + _validate() + _rejected(): the 422 body for a PUT to `group`,
 * or null when it is accepted. Keys the table does not list are stored as sent, never refused.
 */
export function settingsRejection(group: SettingsGroup, body: unknown): Rejection | null {
  if (!isObject(body))
    return reject([{ field: '', message: 'The request body must be a JSON object.' }])
  const errors: FieldError[] = []
  for (const spec of FIELDS[group]) {
    const parts = spec.key.split('.')
    let node: unknown = body
    let found = true
    for (let depth = 0; depth < parts.length; depth++) {
      if (!isObject(node) || !(parts[depth] in node)) {
        found = false
        break
      }
      node = node[parts[depth]]
      if (depth < parts.length - 1 && !isObject(node)) {
        const parent = parts.slice(0, depth + 1).join('.')
        if (!errors.some((e) => e.field === parent))
          errors.push({ field: parent, message: `${parent} must be an object.` })
        found = false
        break
      }
    }
    if (!found) continue
    const why = problem(spec, node)
    if (why) errors.push({ field: spec.key, message: why })
  }
  return errors.length ? reject(errors) : null
}

function reject(errors: FieldError[]): Rejection {
  return { detail: errors[0].message, errors }
}

/** put_settings_system(): a top-level object value merges one level deep, anything else replaces. */
export function mergeSystem(current: Record<string, any>, body: Record<string, any>) {
  const next = { ...current }
  for (const [key, value] of Object.entries(body)) {
    next[key] = isObject(next[key]) && isObject(value) ? { ...next[key], ...value } : value
  }
  return next
}

interface GpsPolicy {
  max_accuracy_m: number
  max_fix_age_s: number
  enabled: boolean
  updated_at: string | null
}

/** GET/PUT /api/v2/settings/gps-policy and GET /api/v2/settings/schema. */
export class MockSettingsExtra implements MockFeature {
  public policy: GpsPolicy = {
    max_accuracy_m: 2.0,
    max_fix_age_s: 10.0,
    enabled: true,
    updated_at: null,
  }
  /** Every PUT body sent to /settings/gps-policy. */
  public readonly policyPuts: unknown[] = []
  /** When set, GET /settings/schema answers this status instead. */
  public schemaFailure: number | null = null
  /** When set, GET /settings/gps-policy answers this status instead. */
  public policyFailure: number | null = null

  constructor(policy: Partial<GpsPolicy> = {}) {
    this.policy = { ...this.policy, ...policy }
  }

  handle(method: HttpMethod, pathname: string, body: any): MockAnswer | null {
    if (pathname === '/api/v2/settings/schema' && method === 'GET') {
      if (this.schemaFailure)
        return { status: this.schemaFailure, payload: { detail: 'schema unavailable' } }
      return { status: 200, payload: schema() }
    }
    if (pathname !== '/api/v2/settings/gps-policy') return null
    if (method === 'GET') {
      if (this.policyFailure)
        return { status: this.policyFailure, payload: { detail: 'policy unavailable' } }
      return { status: 200, payload: this.view() }
    }
    if (method === 'PUT') {
      this.policyPuts.push(body)
      if (!isObject(body))
        return {
          status: 422,
          payload: reject([{ field: '', message: 'The request body must be a JSON object.' }]),
        }
      const errors = this.policyErrors(body)
      if (errors.length) return { status: 422, payload: reject(errors) }
      this.policy = {
        max_accuracy_m: Number(body.max_accuracy_m ?? this.policy.max_accuracy_m),
        max_fix_age_s: Number(body.max_fix_age_s ?? this.policy.max_fix_age_s),
        enabled: Boolean(body.enabled ?? this.policy.enabled),
        updated_at: new Date().toISOString(),
      }
      return { status: 200, payload: this.view() }
    }
    return null
  }

  /** gps_degradation.save_gps_policy(): unknown keys first, then bad values. */
  private policyErrors(body: Record<string, unknown>): FieldError[] {
    const known = ['max_accuracy_m', 'max_fix_age_s', 'enabled']
    const errors: FieldError[] = Object.keys(body)
      .filter((k) => !known.includes(k))
      .map((k) => ({ field: k, message: `Unknown setting '${k}'.` }))
    for (const [key, value] of Object.entries(body)) {
      if (!known.includes(key)) continue
      if (key === 'enabled') {
        if (typeof value !== 'boolean')
          errors.push({ field: key, message: 'enabled must be true or false.' })
        continue
      }
      const lim = GPS_POLICY_LIMITS[key as GpsNumberKey]
      const ok =
        typeof value === 'number' && Number.isFinite(value) && value >= lim.min && value <= lim.max
      if (!ok) {
        errors.push({
          field: key,
          message: `${key} must be a number from ${pyFloat(lim.min)} to ${pyFloat(lim.max)} ${lim.unit}.`,
        })
      }
    }
    return errors
  }

  private view() {
    return {
      ...this.policy,
      limits: JSON.parse(JSON.stringify(GPS_POLICY_LIMITS)),
      applies: 'immediately',
      effect: GPS_EFFECT,
      monitor: { check_interval_s: 1.0 },
    }
  }
}

const DEFAULTS: Record<SettingsGroup | 'gps_policy', Record<string, unknown>> = {
  system: {
    profile_version: '1.0.0',
    hardware: { platform: 'pi5', ai_accelerator: 'hailo8l' },
    network: { hostname: 'lawnberry.local', backend_port: 8081 },
    telemetry: { cadence_hz: 5, latency_targets: { pi5_ms: 250, pi4b_ms: 350 } },
    simulation_mode: true,
    ai_acceleration: 'hailo8l',
  },
  security: { level: 'password_only' },
  remote_access: { enabled: false, provider: 'disabled' },
  maps: { provider: 'osm', style: 'satellite', bypass_external: false, api_key: null },
  gps_policy: {},
}

/** get_settings_schema(): `unsupported` dropped, `default` filled from the store's defaults. */
function schema() {
  const groups: Array<[string, FieldSpec[], string]> = [
    ['system', SYSTEM, '/api/v2/settings/system'],
    ['security', SECURITY, '/api/v2/settings/security'],
    ['remote_access', REMOTE, '/api/v2/settings/remote-access'],
    ['maps', MAPS, '/api/v2/settings/maps'],
    ['gps_policy', GPS, '/api/v2/settings/gps-policy'],
  ]
  const out: Record<string, unknown> = {}
  for (const [name, fields, endpoint] of groups) {
    out[name] = {
      endpoint,
      fields: fields.map(({ unsupported: _u, ...row }) => {
        if (!('default' in row)) {
          let node: any = DEFAULTS[name as keyof typeof DEFAULTS]
          for (const part of row.key.split('.')) node = isObject(node) ? node[part] : undefined
          if (node !== undefined && node !== null) return { ...row, default: node }
        }
        return row
      }),
    }
  }
  return {
    groups: out,
    note: 'Keys not listed are stored as sent but nothing validates or reads them. applies: immediately = read again without a restart; on_restart = read once at startup; stored_only = saved, but nothing acts on it.',
  }
}

// --- secrets: backend/src/core/log_redaction.py (mask_secrets, keep_secrets) -----------------
const SECRET_NAME =
  /password|passwd|passphrase|secret|token|api[_-]?key|private[_-]?key|auth[_-]?key|credential|psk/i
const HINT_MIN_LENGTH = 12
const HINT_PREFIX = '…'
const emptyValue = (v: unknown) =>
  v === null || v === undefined || v === '' ||
  (Array.isArray(v) && v.length === 0) ||
  (isObject(v) && Object.keys(v).length === 0)

/** mask_secrets(): every secret becomes {"configured": bool, "hint": str | null}. */
export function maskSecrets(data: unknown): unknown {
  if (Array.isArray(data)) return data.map(maskSecrets)
  if (!isObject(data)) return data
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(data)) {
    out[k] = SECRET_NAME.test(k)
      ? {
          configured: !emptyValue(v),
          hint: typeof v === 'string' && v.length >= HINT_MIN_LENGTH ? HINT_PREFIX + v.slice(-4) : null,
        }
      : maskSecrets(v)
  }
  return out
}

function keepsStored(value: unknown): boolean {
  if (value === null || value === undefined) return true
  if (typeof value === 'string') {
    const text = value.trim()
    return !text || text.startsWith(HINT_PREFIX) || !text.replace(/^[*•]+|[*•]+$/g, '')
  }
  return isObject(value) && 'configured' in value && value.clear !== true
}

/** keep_secrets(): an omitted, empty or masked secret is the stored one; {"clear": true} removes it. */
export function keepSecrets(stored: unknown, incoming: Record<string, unknown>): Record<string, unknown> {
  const old = isObject(stored) ? stored : {}
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(incoming)) {
    if (!SECRET_NAME.test(key)) out[key] = isObject(value) ? keepSecrets(old[key], value) : value
    else if (isObject(value) && value.clear === true) out[key] = null
    else if (keepsStored(value)) out[key] = old[key]
    else out[key] = value
  }
  for (const [key, value] of Object.entries(old)) {
    if (!(key in out) && SECRET_NAME.test(key)) out[key] = value
  }
  return out
}
