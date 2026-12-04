// The rules of backend/src/api/routers/diagnostics.py and backend/src/core/log_redaction.py for
// the Playwright mock: GET /diagnostics/summary and GET /diagnostics/logs with the fixed file-id
// set (anything else is 422, nothing is ever opened by name), the at-or-above level filter, the
// plain case-insensitive search on the redacted text, `limit` 1..500, `before` as an exclusive
// byte offset, the 1 MiB scan cap and the "[redacted]" marker with its count.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

const LOG_BASENAME = 'lawnberry.log'
export const LOG_FILE_IDS = ['current', '1', '2', '3', '4', '5'] as const
const MAX_LINES = 500
const MAX_BYTES_SCANNED = 1024 * 1024
const MAX_MESSAGE_CHARS = 2000
const MAX_QUERY_CHARS = 100
const LEVELS: Record<string, number> = { DEBUG: 10, INFO: 20, WARNING: 30, ERROR: 40, CRITICAL: 50 }
const REDACTED = '[redacted]'

// --- log_redaction.redact_text ---------------------------------------------------------------
const KEYS =
  '(?:password|passwd|secret|token|api[_-]?key|authorization|bearer|cookie|ntrip[_-]?(?:pass|password|user|username))'
const KEY = `[\\w.-]{0,40}?${KEYS}[\\w.-]{0,40}`
const PRIVACY = [
  /(Authorization:\s*Bearer)\s+[^\s]+/gi,
  /(token[:=]\s*)[^\s,;]+/gi,
  /(api[_-]?key[:=]\s*)[^\s,;]+/gi,
  /(password[:=]\s*)[^\s,;]+/gi,
]
const KEY_VALUE = new RegExp(
  `((["']?)${KEY}\\2\\s*[:=]\\s*)("(?:[^"\\\\]|\\\\.)*"|'[^']*'|(?:(?:Basic|Bearer|Digest)\\s+)?[^\\s,;&}\\]"'\\\\]+)`,
  'gi'
)
const KEY_BLOB = new RegExp(`(${KEY}\\s+)([A-Za-z0-9+/=_-]{32,})`, 'gi')
const BEARER = /(\bBearer\s+)([A-Za-z0-9._~+/=-]{8,})/gi
const URL_CREDS = /(\b[a-z][a-z0-9+.-]*:\/\/)[^\s/@:]+:[^\s/@]*@/gi

const already = (v: string) => v.toLowerCase().includes('[redacted') || v.includes('***')

export function redactText(input: string): [string, number] {
  let text = input.slice(0, 10_000)
  let count = 0
  text = text.replace(URL_CREDS, (_m, scheme: string) => {
    count++
    return `${scheme}***@`
  })
  for (const p of PRIVACY) {
    text = text.replace(p, (m: string, head: string) => {
      if (already(m.slice(head.length))) return m
      count++
      return head + (/[A-Za-z0-9]$/.test(head) ? ' ' : '') + REDACTED
    })
  }
  const keyed = (m: string, key: string, val: string) => {
    if (already(val)) return m
    count++
    const quote = val[0] === '"' || val[0] === "'" ? val[0] : ''
    return `${key}${quote}${REDACTED}${quote}`
  }
  text = text.replace(KEY_VALUE, (m, key, _kq, val) => keyed(m, key, val))
  text = text.replace(KEY_BLOB, (m, key, val) => keyed(m, key, val))
  text = text.replace(BEARER, (m, key, val) => keyed(m, key, val))
  return [text, count]
}

// --- summary ---------------------------------------------------------------------------------
const SAFETY_NOTE =
  "E-stop triggers are listed only when they came through POST /api/v2/control/emergency or /api/v2/control/emergency-stop, the routes that write the audit log; a trigger from /nav/mode, the tractor route, an interlock or the watchdog is not recorded there, and the audit row holds no reason. E-stop clears are not recorded anywhere, so no estop_clear event can appear: only the current latch (estop above) is known. Interlock events come from the safety monitor's in-memory list (the last 100) and are lost on restart."

const svc = (
  id: string,
  name: string,
  state: string,
  detail: string | null,
  source: string,
  available = true
) => ({
  id,
  name,
  state,
  detail,
  available,
  source,
})

/** A SIM backend as diagnostics.py reports it: the camera service is not running. */
export function summaryExample(sim = true) {
  return {
    backend: {
      version: '2.0.0',
      version_source: 'FastAPI app version (backend/src/main.py)',
      commit: 'd09a8ba3f1c2e4b5a6978877665544332211aabb',
      uptime_s: 3725.4,
      uptime_source: 'api/routers/maintenance.py',
      sim_mode: sim,
      pid: 4242,
      python: '3.11.9',
    },
    services: [
      svc(
        'camera',
        'Camera',
        'unknown',
        'The camera service is not running or cannot be reached.',
        "camera_ipc_client.send_command('get_status')",
        false
      ),
      svc('gps', 'GPS', 'online', 'gps_mode=lc29h_uart', 'sensor_manager.gps'),
      svc('imu', 'IMU', 'online', null, 'sensor_manager.imu'),
      svc(
        'controller_link',
        'Controller link',
        'ok',
        'role=primary, source=simulated, ',
        'controller_link_service.status()'
      ),
      svc('power', 'Power monitor', 'online', null, 'sensor_manager.power'),
      svc(
        'weather',
        'Weather (BME280 only)',
        'online',
        'No OpenWeather: the weather routes pass no coordinates, so nothing is sent out.',
        'sensor_manager.environmental.status'
      ),
      svc(
        'ntrip',
        'NTRIP corrections',
        'unknown',
        'No NTRIP forwarder in this backend; corrections, if any, come from rtk-corrections.service.',
        'sensors.external_corrections_state()',
        false
      ),
      svc('database', 'Database', 'ok', null, 'persistence.get_connection() SELECT 1'),
      svc(
        'telemetry',
        'Telemetry stream',
        'running',
        'clients=1, cadence=5 Hz',
        'websocket_hub._telemetry_task'
      ),
    ],
    estop: { latched: false, reason: null as string | null },
    safety_events: [] as any[],
    safety_events_note: SAFETY_NOTE,
    generated_at: new Date().toISOString(),
  }
}

/** One JSON log line as backend/src/core/logging.py writes it. */
export function logLine(
  message: string,
  level = 'INFO',
  logger = 'backend.src.main',
  at = new Date()
) {
  return JSON.stringify({ timestamp: at.toISOString(), level, logger, message })
}

function bad(field: string, message: string): MockAnswer {
  return { status: 422, payload: { detail: message, errors: [{ field, message }] } }
}

/** Python int(): optional sign, digits with single underscores, surrounding whitespace. */
function pyInt(raw: string): number | null {
  return /^\s*[+-]?\d+(_\d+)*\s*$/.test(raw) ? parseInt(raw.replace(/_/g, ''), 10) : null
}

const enc = new TextEncoder()
const dec = new TextDecoder()

export class MockDiagnostics implements MockFeature {
  public summary = summaryExample(true)
  /** Log files by id, oldest line first; an absent id has no file. */
  public files: Partial<Record<(typeof LOG_FILE_IDS)[number], string[]>> = {}
  /** When set, GET /diagnostics/summary answers this status instead. */
  public summaryFailure: number | null = null
  /** The query string of every /diagnostics/logs request, as received. */
  public readonly logQueries: string[] = []

  constructor(
    opts: { sim?: boolean; files?: Partial<Record<(typeof LOG_FILE_IDS)[number], string[]>> } = {}
  ) {
    this.summary = summaryExample(opts.sim ?? true)
    this.files = opts.files ?? {}
  }

  /** Append lines to a file (the follow tests write while the page polls). */
  append(lines: string[], file: (typeof LOG_FILE_IDS)[number] = 'current') {
    this.files[file] = [...(this.files[file] ?? []), ...lines]
  }

  handle(
    method: HttpMethod,
    pathname: string,
    _body: unknown,
    query: URLSearchParams
  ): MockAnswer | null {
    if (method !== 'GET') return null
    if (pathname === '/api/v2/diagnostics/summary') {
      if (this.summaryFailure)
        return { status: this.summaryFailure, payload: { detail: 'diagnostics unavailable' } }
      return { status: 200, payload: { ...this.summary, generated_at: new Date().toISOString() } }
    }
    if (pathname === '/api/v2/diagnostics/logs') {
      this.logQueries.push(query.toString())
      return this.logs(query)
    }
    return null
  }

  private logs(qp: URLSearchParams): MockAnswer {
    const fileId = qp.get('file') ?? 'current'
    if (!(LOG_FILE_IDS as readonly string[]).includes(fileId)) {
      return bad('file', `file must be one of: ${LOG_FILE_IDS.join(', ')}.`)
    }
    const level = qp.get('level')
    if (level !== null && !(level in LEVELS))
      return bad('level', `level must be one of: ${Object.keys(LEVELS).join(', ')}.`)
    const q = qp.get('q')
    if (q !== null && q.length > MAX_QUERY_CHARS)
      return bad('q', `q must be at most ${MAX_QUERY_CHARS} characters.`)
    const limit = pyInt(qp.get('limit') ?? '200') ?? 0
    if (limit < 1 || limit > MAX_LINES)
      return bad('limit', `limit must be a whole number from 1 to ${MAX_LINES}.`)
    let before: number | null = null
    const rawBefore = qp.get('before')
    if (rawBefore !== null) {
      const n = pyInt(rawBefore) ?? -1
      if (n < 0) return bad('before', 'before must be a byte offset, 0 or more.')
      before = n
    }

    const bytesOf = (id: string) => {
      const lines = this.files[id as (typeof LOG_FILE_IDS)[number]]
      return lines ? enc.encode(lines.map((l) => `${l}\n`).join('')) : null
    }
    const files = LOG_FILE_IDS.map((id) => {
      const b = bytesOf(id)
      return { id, exists: b !== null, size_bytes: b?.length ?? 0 }
    })
    const row = files.find((f) => f.id === fileId)!
    const body: any = {
      file: fileId,
      exists: row.exists,
      size_bytes: row.size_bytes,
      lines: [],
      next_before: null,
      truncated: false,
      redactions: 0,
      match: { level, level_match: 'at_or_above', q },
      limits: { max_lines: MAX_LINES, max_bytes_scanned: MAX_BYTES_SCANNED },
      files,
    }
    const bytes = bytesOf(fileId)
    if (!bytes) return { status: 200, payload: body }

    const size = bytes.length
    const end = before === null ? size : Math.min(before, size)
    const start = Math.max(0, end - MAX_BYTES_SCANNED)
    const chunk = bytes.subarray(start, end)
    let skip = 0
    if (start > 0) {
      const nl = chunk.indexOf(10)
      skip = nl < 0 ? chunk.length : nl + 1
    }
    const lines: Array<[number, string]> = []
    for (let pos = skip; pos < chunk.length; ) {
      const nl = chunk.indexOf(10, pos)
      const stop = nl < 0 ? chunk.length : nl + 1
      const text = dec.decode(chunk.subarray(pos, stop))
      if (text.trim()) lines.push([start + pos, text])
      pos = stop
    }

    let redactions = 0
    const kept: any[] = []
    let stoppedAt: number | null = null
    for (const [offset, raw] of lines.reverse()) {
      const [entry, n] = this.entry(offset, raw)
      if (!wanted(entry, level, q)) continue
      redactions += n
      kept.push(entry)
      if (kept.length >= limit) {
        stoppedAt = offset
        break
      }
    }
    if (stoppedAt !== null) body.next_before = stoppedAt > 0 ? stoppedAt : null
    else if (start > 0) body.next_before = skip < chunk.length ? start + skip : start
    body.lines = kept
    body.redactions = redactions
    body.truncated = body.next_before !== null
    return { status: 200, payload: body }
  }

  private entry(offset: number, raw: string): [any, number] {
    const text = raw.replace(/[\r\n]+$/, '')
    let parsed: unknown = null
    try {
      parsed = JSON.parse(text)
    } catch {
      parsed = null
    }
    let entry: any
    let n: number
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const p = parsed as Record<string, unknown>
      const bodyText = typeof p.message === 'string' ? p.message : JSON.stringify(p.message ?? null)
      const [message, count] = redactText(bodyText)
      n = count
      entry = {
        offset,
        timestamp: p.timestamp ?? null,
        level: p.level ?? null,
        logger: p.logger ?? null,
        message,
      }
    } else {
      const [message, count] = redactText(text)
      n = count
      entry = { offset, timestamp: null, level: null, logger: null, message, raw: message }
    }
    if (entry.message.length > MAX_MESSAGE_CHARS) {
      entry.message = entry.message.slice(0, MAX_MESSAGE_CHARS)
      entry.message_truncated = true
    }
    if ('raw' in entry) entry.raw = entry.message
    return [entry, n]
  }
}

function wanted(entry: any, level: string | null, q: string | null) {
  if (level !== null) {
    const have = LEVELS[String(entry.level ?? '').toUpperCase()]
    if (have === undefined || have < LEVELS[level]) return false
  }
  return q === null || entry.message.toLowerCase().includes(q.toLowerCase())
}

export { LOG_BASENAME }
