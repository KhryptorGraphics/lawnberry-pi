/**
 * What an axios error means for the operator, kept apart from how it is worded.
 *
 * - 'refused'      the backend answered and said no (503, 409, 401, 404 ...); `detail` is its reason
 * - 'rate-limited' 429; `retryAfterS` comes from Retry-After
 * - 'no-answer'    nothing came back (offline, timeout, proxy down): the command is NOT confirmed
 */
export interface ApiFailure {
  kind: 'refused' | 'rate-limited' | 'no-answer'
  status: number | null
  /** The backend's own words when it gave any. */
  detail: string | null
  retryAfterS: number | null
}

interface AxiosLike {
  response?: {
    status?: number
    data?: { detail?: unknown } | null
    headers?: Record<string, unknown>
  }
  code?: string
  message?: string
}

function detailText(detail: unknown): string | null {
  if (typeof detail === 'string' && detail.trim()) return detail.trim()
  if (Array.isArray(detail) && detail.length) {
    // FastAPI validation errors: [{loc, msg, type}]
    const msgs = detail
      .map((d) =>
        d && typeof d === 'object' && 'msg' in d ? String((d as { msg: unknown }).msg) : null
      )
      .filter(Boolean)
    if (msgs.length) return msgs.join('; ')
  }
  return null
}

export function describeApiFailure(error: unknown): ApiFailure {
  const e = (error ?? {}) as AxiosLike
  const status = typeof e.response?.status === 'number' ? e.response.status : null
  if (status === null) return { kind: 'no-answer', status: null, detail: null, retryAfterS: null }
  const detail = detailText(e.response?.data?.detail)
  if (status === 429) {
    const raw = Number(e.response?.headers?.['retry-after'])
    return {
      kind: 'rate-limited',
      status,
      detail,
      retryAfterS: Number.isFinite(raw) && raw > 0 ? raw : 1,
    }
  }
  return { kind: 'refused', status, detail, retryAfterS: null }
}

/** One line for an inline message. `what` names the action that failed. */
export function failureText(f: ApiFailure, what: string): string {
  if (f.kind === 'no-answer') return `${what}: no answer from the mower. It is not confirmed.`
  if (f.kind === 'rate-limited') return `${what}: too many requests, retry in ${f.retryAfterS} s.`
  return f.detail ? `${what}: ${f.detail}` : `${what}: refused (HTTP ${f.status}).`
}

export function failureMessage(error: unknown, what: string): string {
  return failureText(describeApiFailure(error), what)
}
