/** Telemetry older than this is shown as stale: dimmed, with its age. */
export const STALE_AFTER_MS = 2000

export type FreshnessState = 'none' | 'live' | 'stale'

export interface Freshness {
  state: FreshnessState
  /** Age of the last message in ms, or null when none has arrived yet. */
  ageMs: number | null
  /** Short label for the status bar, e.g. "0.4 s", "12 s", "3 min", "no data". */
  label: string
}

/** Human-readable age. Sub-10 s keeps one decimal so a stalled feed visibly counts up. */
export function formatAge(ageMs: number): string {
  const seconds = Math.max(0, ageMs) / 1000
  if (seconds < 10) return `${seconds.toFixed(1)} s`
  if (seconds < 60) return `${Math.floor(seconds)} s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min`
  return `${Math.floor(seconds / 3600)} h`
}

/**
 * Classify telemetry by the client-clock time it was received, never by a
 * server timestamp: the mower's clock and the phone's clock are not in sync.
 * A value stays "live" only while messages keep arriving AND the link is up.
 */
export function telemetryFreshness(
  lastReceivedAt: number | null | undefined,
  now: number,
  connected: boolean
): Freshness {
  if (!lastReceivedAt) return { state: 'none', ageMs: null, label: 'no data' }
  const ageMs = Math.max(0, now - lastReceivedAt)
  const state: FreshnessState = connected && ageMs <= STALE_AFTER_MS ? 'live' : 'stale'
  return { state, ageMs, label: formatAge(ageMs) }
}
