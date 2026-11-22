// Ground truth: backend/src/api/routers/diagnostics.py (GET /api/v2/diagnostics/summary and
// /api/v2/diagnostics/logs). Read only: nothing here starts motion, the blade or the engine.
import type { Tone } from '@/utils/controllerView'

export interface BackendBlock {
  version: string
  version_source?: string
  commit: string | null
  commit_note?: string
  uptime_s: number | null
  uptime_source?: string
  sim_mode: boolean
  pid: number
  python: string
}

export interface ServiceRow {
  id: string
  name: string
  /** The state string the backend holds, verbatim. */
  state: string
  detail: string | null
  available: boolean
  source: string
}

export type SafetyKind = 'estop_trigger' | 'estop_clear' | 'interlock_activate' | 'interlock_clear'

export interface SafetyEvent {
  at: string | null
  kind: SafetyKind | string
  reason: string | null
  detail: string | null
  source: string
}

export interface DiagnosticsSummary {
  backend: BackendBlock
  services: ServiceRow[]
  estop: { latched: boolean; reason: string | null }
  safety_events: SafetyEvent[]
  safety_events_note: string
  generated_at: string
}

/** The only files the log route opens; the client never sends a path or a name. */
export const LOG_FILE_IDS = ['current', '1', '2', '3', '4', '5'] as const
export type LogFileId = (typeof LOG_FILE_IDS)[number]

/** The backend's level filter is "at or above" (match.level_match). */
export const LOG_LEVELS = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'] as const
export type LogLevel = (typeof LOG_LEVELS)[number]

export const MAX_QUERY_CHARS = 100
/** The most lines this page keeps on screen (also the backend's per-request maximum). */
export const MAX_RENDERED_LINES = 500

export interface LogLine {
  offset: number
  timestamp: string | null
  level: string | null
  logger: string | null
  message: string
  /** Present for a line that is not JSON; equal to `message`. */
  raw?: string
  message_truncated?: boolean
}

export interface LogsResponse {
  file: LogFileId
  exists: boolean
  size_bytes: number
  lines: LogLine[]
  next_before: number | null
  truncated: boolean
  redactions: number
  match?: { level: string | null; level_match: string; q: string | null }
  limits: { max_lines: number; max_bytes_scanned: number }
  files: Array<{ id: string; exists: boolean; size_bytes: number }>
}

// Every state string the backend can hold today (sensor_data.SensorStatus, camera_stream.CameraMode,
// controller_link.PeerStatus, systemd is-active words, the hub and the database probe). Anything
// else is shown verbatim as unknown: no state is guessed green.
const TONES: Record<string, Tone> = {
  online: 'ok',
  ok: 'ok',
  connected: 'ok',
  active: 'ok',
  streaming: 'ok',
  snapshot: 'ok',
  recording: 'ok',
  running: 'ok',
  calibrating: 'warn',
  late: 'warn',
  idle: 'warn',
  offline: 'warn',
  disconnected: 'warn',
  inactive: 'warn',
  activating: 'warn',
  deactivating: 'warn',
  reloading: 'warn',
  error: 'fault',
  failed: 'fault',
  lost: 'fault',
  not_configured: 'unknown',
  unknown: 'unknown',
}

/** Unavailable, or available but its state is "unknown": one "Not available" presentation. */
export function serviceUnavailable(row: ServiceRow): boolean {
  return !row.available || row.state === 'unknown'
}

export function serviceTone(row: ServiceRow): Tone {
  if (serviceUnavailable(row)) return 'unknown'
  return TONES[row.state] ?? 'unknown'
}

export function serviceText(row: ServiceRow): string {
  if (serviceUnavailable(row)) return 'Not available'
  return row.state.replace(/_/g, ' ')
}

export const SAFETY_KIND_TEXT: Record<SafetyKind, string> = {
  estop_trigger: 'E-stop triggered',
  estop_clear: 'E-stop cleared',
  interlock_activate: 'Interlock on',
  interlock_clear: 'Interlock cleared',
}

export function levelTone(level: string | null): Tone | null {
  switch ((level ?? '').toUpperCase()) {
    case 'CRITICAL':
    case 'ERROR':
      return 'fault'
    case 'WARNING':
      return 'warn'
    case 'INFO':
      return 'signal'
    case 'DEBUG':
      return 'unknown'
    default:
      return null
  }
}

export function formatUptime(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds))
  const d = Math.floor(s / 86400)
  const h = Math.floor((s % 86400) / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = s % 60
  const pad = (n: number) => String(n).padStart(2, '0')
  return d > 0 ? `${d} d ${pad(h)}:${pad(m)}:${pad(sec)}` : `${pad(h)}:${pad(m)}:${pad(sec)}`
}

export function formatBytes(b: number): string {
  if (b >= 1048576) return `${(b / 1048576).toFixed(1)} MB`
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`
  return `${b} B`
}
