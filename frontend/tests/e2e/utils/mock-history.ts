// Job history by the rules of backend/src/api/routers/history.py and
// backend/src/scheduler/history_recorder.py: records are stored oldest first,
// listed newest first, limit 1..100 (default 20), offset >= 0, an optional
// outcome filter; a bad query answers 422 {detail, errors: [{field, message}]}.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'
import { isoUtc } from './mock-schedules'

const OUTCOMES = ['completed', 'aborted', 'failed', 'unknown']

export class MockHistory implements MockFeature {
  /** job_history_v2.json: oldest first. */
  records: any[] = []
  recorder = { running: true, method: 'polling', interval_s: 2.0 }

  /** Append one finished run; the fields the recorder writes, with plausible values. */
  addRun(over: Record<string, unknown> = {}): any {
    const n = this.records.length + 1
    const ended = Date.now() - (60 - n) * 3600_000
    const duration = 1800 + n * 60
    const record = {
      id: `run-${n}`,
      mission_id: `mission-${n}`,
      mission_name: `Run ${n}`,
      planning_job_id: `job-${n}`,
      planning_job_name: `Front lawn ${n}`,
      zones: ['front'],
      pattern: null,
      pattern_note: 'not recorded',
      started_at_utc: isoUtc(ended - duration * 1000),
      ended_at_utc: isoUtc(ended),
      duration_s: duration,
      outcome: 'completed',
      reason: null,
      reason_detail: null,
      waypoints_total: 40,
      waypoints_reached: 40,
      completion_percentage: 100.0,
      distance_m: null,
      distance_note: 'not reported by navigation',
      ...over,
    }
    this.records.push(record)
    return record
  }

  handle(
    method: HttpMethod,
    pathname: string,
    _body: any,
    query: URLSearchParams
  ): MockAnswer | null {
    if (method !== 'GET' || !pathname.startsWith('/api/v2/history/jobs')) return null
    const one = /^\/api\/v2\/history\/jobs\/([^/]+)$/.exec(pathname)
    if (one) {
      const record = this.records.find((r) => r.id === decodeURIComponent(one[1]))
      return record
        ? { status: 200, payload: record }
        : { status: 404, payload: { detail: 'History record not found.' } }
    }
    if (pathname !== '/api/v2/history/jobs') return null

    const errors: Array<{ field: string; message: string }> = []
    const int = (name: string, fallback: number, min: number, max?: number) => {
      const raw = query.get(name)
      if (raw === null) return fallback
      if (!/^-?\d+$/.test(raw.trim())) {
        errors.push({
          field: name,
          message: 'Input should be a valid integer, unable to parse string as an integer.',
        })
        return fallback
      }
      const v = Number(raw)
      if (v < min)
        errors.push({ field: name, message: `Input should be greater than or equal to ${min}.` })
      else if (max !== undefined && v > max)
        errors.push({ field: name, message: `Input should be less than or equal to ${max}.` })
      return v
    }
    const limit = int('limit', 20, 1, 100)
    const offset = int('offset', 0, 0)
    const outcome = query.get('outcome')
    if (outcome !== null && !OUTCOMES.includes(outcome))
      errors.push({
        field: 'outcome',
        message: "Input should be 'completed', 'aborted', 'failed' or 'unknown'.",
      })
    if (errors.length) {
      const detail =
        errors.length === 1
          ? errors[0].message
          : `${errors.length} fields need attention: ${errors.map((e) => e.field).join(', ')}.`
      return { status: 422, payload: { detail, errors } }
    }
    let items = [...this.records].reverse()
    if (outcome) items = items.filter((r) => r.outcome === outcome)
    return {
      status: 200,
      payload: {
        items: items.slice(offset, offset + limit),
        total: items.length,
        limit,
        offset,
        recorder: this.recorder,
      },
    }
  }
}
