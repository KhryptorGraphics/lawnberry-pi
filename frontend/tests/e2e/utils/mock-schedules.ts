// Mowing schedules and their due reminders, by the rules of
// backend/src/api/routers/schedules.py, backend/src/models/schedule.py and
// backend/src/scheduler/{schedule_rules,schedule_runner}.py. Reminders are
// raised by specs (makeDue), not by a clock: the backend's runner ticks every
// 20 s, which no spec should wait for. Nothing here starts the mower either.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

export const DAYS = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'] as const // index == Python weekday()
const OPEN = new Set(['due', 'acknowledged'])
export const STATEMENT = 'Schedules remind; they never start the mower.'
const DUE_WINDOW = { default: 60, min: 5, max: 720 }
const HHMM = /^([01]\d|2[0-3]):[0-5]\d$/
// skip_if option -> (weather snapshot key, words), SKIP_MEASUREMENTS in schedule_runner.py.
const SKIP = { raining: ['raining', 'rain'], wind_above_ms: ['wind_speed_ms', 'wind'] } as const

type FieldError = { field: string; message: string }
const sentence = (m: string) => (m.endsWith('.') ? m : `${m}.`)
const repr = (v: string) => `'${v}'`

/** Python's datetime.isoformat() for an aware UTC instant: "+00:00", microseconds when non-zero. */
export function isoUtc(ms: number): string {
  const s = new Date(ms).toISOString()
  return ms % 1000 ? `${s.slice(0, 19)}.${s.slice(20, 23)}000+00:00` : `${s.slice(0, 19)}+00:00`
}

function offsetMinutes(ms: number, tz: string): number {
  const p = Object.fromEntries(
    new Intl.DateTimeFormat('en-US', {
      timeZone: tz,
      hourCycle: 'h23',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    })
      .formatToParts(new Date(ms))
      .map((x) => [x.type, x.value])
  )
  const wall = Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour, +p.minute, +p.second)
  return Math.round((wall - Math.floor(ms / 1000) * 1000) / 60000)
}

/** isoformat() of the instant in `tz`, e.g. 2026-11-23T07:30:00-05:00. */
export function isoLocal(ms: number, tz: string): string {
  const off = offsetMinutes(ms, tz)
  const wall = new Date(ms + off * 60000).toISOString().slice(0, 19)
  const a = Math.abs(off)
  return `${wall}${off < 0 ? '-' : '+'}${String(Math.floor(a / 60)).padStart(2, '0')}:${String(a % 60).padStart(2, '0')}`
}

/** A wall time in `tz` as UTC ms, PEP 495 fold=0 (a skipped time moves forward, a repeated one is the first). */
function wallToUtc(y: number, m: number, d: number, hh: number, mm: number, tz: string): number {
  const guess = Date.UTC(y, m, d, hh, mm)
  const first = guess - offsetMinutes(guess, tz) * 60000
  const off2 = offsetMinutes(first, tz)
  const second = guess - off2 * 60000
  return offsetMinutes(second, tz) === off2 ? second : first
}

function validZone(tz: string): boolean {
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: tz })
    return true
  } catch {
    return false
  }
}

/** next_occurrence(): the first fire strictly after `after`, within 8 days; null when disabled. */
export function nextFire(s: any, after: number): number | null {
  if (!s.enabled) return null
  const [hh, mm] = s.time.split(':').map(Number)
  const p = isoLocal(after, s.timezone)
  const base = Date.UTC(+p.slice(0, 4), +p.slice(5, 7) - 1, +p.slice(8, 10))
  for (let i = -1; i <= 9; i++) {
    const day = new Date(base + i * 86400000)
    if (!s.days.includes(DAYS[(day.getUTCDay() + 6) % 7])) continue
    const fire = wallToUtc(
      day.getUTCFullYear(),
      day.getUTCMonth(),
      day.getUTCDate(),
      hh,
      mm,
      s.timezone
    )
    if (fire > after && fire <= after + 8 * 86400000) return fire
  }
  return null
}

export class MockSchedules implements MockFeature {
  /** id -> stored schedule (without next_run), as schedules_v2.json holds it. */
  schedules: Record<string, any> = {}
  /** Reminders, oldest first, as schedule_due_v2.json holds them. */
  dueItems: any[] = []
  dueWindowMinutes = DUE_WINDOW.default
  /** The OS timezone the backend falls back to. */
  defaultTimezone = 'UTC'
  private nextId = 1
  /** GET /planning/jobs as the planning router stores it. */
  private readonly planningJobs: () => any[]
  /** The weather service's snapshot: its keys decide which skip_if rules exist. */
  private readonly weather: () => Record<string, unknown>

  constructor(planningJobs: () => any[], weather: () => Record<string, unknown>) {
    this.planningJobs = planningJobs
    this.weather = weather
  }

  // --- spec helpers -----------------------------------------------------------------
  /** Store a schedule directly; returns it with next_run. */
  seedSchedule(over: Record<string, unknown> = {}): any {
    const now = isoUtc(Date.now())
    const s = {
      id: `sched-${this.nextId++}`,
      name: 'Front lawn',
      enabled: true,
      days: ['mon', 'wed', 'fri'],
      time: '07:30',
      timezone: this.defaultTimezone,
      job: { planning_job_id: null, zones: ['front'], pattern: null },
      skip_if: { raining: false, wind_above_ms: null },
      created_at: now,
      updated_at: now,
      ...over,
    }
    this.schedules[s.id] = s
    return this.view(s, Date.now())
  }

  /** What the runner does at a fire time: raise a reminder for the schedule, due `minutesAgo` ago. */
  makeDue(
    scheduleId: string,
    opts: { minutesAgo?: number; status?: string; note?: string | null } = {}
  ): any {
    const s = this.schedules[scheduleId]
    if (!s) throw new Error(`no schedule ${scheduleId}`)
    const fire = Math.floor((Date.now() - (opts.minutesAgo ?? 1) * 60000) / 60000) * 60000
    const item = {
      id: `due-${this.nextId++}`,
      schedule_id: s.id,
      schedule_name: s.name,
      job: s.job,
      due_at_utc: isoUtc(fire),
      due_at_local: isoLocal(fire, s.timezone),
      timezone: s.timezone,
      expires_at_utc: isoUtc(fire + this.dueWindowMinutes * 60000),
      status: opts.status ?? 'due',
      status_at_utc: isoUtc(Date.now()),
      note: opts.note ?? null,
      started: null,
    }
    this.dueItems.push(item)
    return item
  }

  // --- the router -------------------------------------------------------------------
  handle(method: HttpMethod, pathname: string, body: any): MockAnswer | null {
    if (!pathname.startsWith('/api/v2/schedules')) return null
    const now = Date.now()
    if (pathname === '/api/v2/schedules') {
      if (method === 'GET') {
        return {
          status: 200,
          payload: {
            schedules: Object.values(this.schedules).map((s) => this.view(s, now)),
            server_time_utc: isoUtc(now),
            default_timezone: this.defaultTimezone,
            statement: STATEMENT,
          },
        }
      }
      if (method === 'POST') {
        const fields = this.validated(body)
        if ('status' in fields) return fields
        const s = {
          ...fields,
          id: `sched-${this.nextId++}`,
          created_at: isoUtc(now),
          updated_at: isoUtc(now),
        }
        this.schedules[s.id] = s
        return { status: 201, payload: this.view(s, now) }
      }
      return null
    }
    if (pathname === '/api/v2/schedules/options' && method === 'GET') {
      return {
        status: 200,
        payload: {
          days: [...DAYS],
          skip_if: this.skipCapabilities(),
          due_window_minutes: { value: this.dueWindowMinutes, ...DUE_WINDOW },
          default_timezone: this.defaultTimezone,
        },
      }
    }
    if (pathname === '/api/v2/schedules/settings' && method === 'PUT') {
      if (!isObject(body))
        return invalid([{ field: 'body', message: 'The request body must be a JSON object.' }])
      const errs = forbidExtra(body, ['due_window_minutes'])
      const v = body.due_window_minutes
      if (!('due_window_minutes' in body))
        errs.unshift({ field: 'due_window_minutes', message: 'This field is required.' })
      else if (!Number.isInteger(v))
        errs.unshift({ field: 'due_window_minutes', message: 'Input should be a valid integer.' })
      else if (v < DUE_WINDOW.min)
        errs.unshift({
          field: 'due_window_minutes',
          message: `Input should be greater than or equal to ${DUE_WINDOW.min}.`,
        })
      else if (v > DUE_WINDOW.max)
        errs.unshift({
          field: 'due_window_minutes',
          message: `Input should be less than or equal to ${DUE_WINDOW.max}.`,
        })
      if (errs.length) return invalid(errs)
      this.dueWindowMinutes = v
      return { status: 200, payload: { due_window_minutes: v } }
    }
    if (pathname === '/api/v2/schedules/due' && method === 'GET') {
      this.expireOpen(now)
      const newest = [...this.dueItems].sort((a, b) => b.due_at_utc.localeCompare(a.due_at_utc))
      return {
        status: 200,
        payload: {
          due: newest.filter((i) => OPEN.has(i.status)),
          history: newest.slice(0, 50),
          poll_interval_s: 15,
        },
      }
    }
    const due = /^\/api\/v2\/schedules\/due\/([^/]+)\/(acknowledge|skip|started)$/.exec(pathname)
    if (due && method === 'POST')
      return this.dueAction(decodeURIComponent(due[1]), due[2], body, now)

    const one = /^\/api\/v2\/schedules\/([^/]+)$/.exec(pathname)
    if (!one) return null
    const id = decodeURIComponent(one[1])
    const current = this.schedules[id]
    const notFound = { status: 404, payload: { detail: 'Schedule not found.' } }
    if (method === 'GET')
      return current ? { status: 200, payload: this.view(current, now) } : notFound
    if (method === 'DELETE') {
      if (!current) return notFound
      delete this.schedules[id]
      return { status: 204 }
    }
    if (method === 'PUT') {
      if (!current) return notFound // checked before the body, as the router does
      const fields = this.validated(body)
      if ('status' in fields) return fields
      const s = { ...fields, id, created_at: current.created_at, updated_at: isoUtc(now) }
      this.schedules[id] = s
      return { status: 200, payload: this.view(s, now) }
    }
    if (method === 'PATCH') {
      if (!isObject(body))
        return invalid([{ field: 'body', message: 'The request body must be a JSON object.' }])
      const errs = forbidExtra(body, ['enabled'])
      if (!('enabled' in body))
        errs.unshift({ field: 'enabled', message: 'This field is required.' })
      else if (typeof body.enabled !== 'boolean')
        errs.unshift({
          field: 'enabled',
          message: 'Input should be a valid boolean, unable to interpret input.',
        })
      if (errs.length) return invalid(errs)
      if (!current) return notFound
      const s = { ...current, enabled: body.enabled, updated_at: isoUtc(now) }
      this.schedules[id] = s
      return { status: 200, payload: this.view(s, now) }
    }
    return null
  }

  private view(s: any, now: number) {
    const fire = nextFire(s, now)
    return {
      ...s,
      next_run:
        fire === null
          ? null
          : { utc: isoUtc(fire), local: isoLocal(fire, s.timezone), timezone: s.timezone },
    }
  }

  private skipCapabilities() {
    const snapshot = this.weather()
    const reported = Object.keys(snapshot)
      .filter((k) => k !== 'timestamp' && k !== 'source')
      .sort()
    const said = reported.length ? reported.join(', ') : 'nothing'
    const caps: Record<string, { available: boolean; reason: string | null }> = {}
    for (const [option, [key, words]] of Object.entries(SKIP)) {
      caps[option] =
        key in snapshot
          ? { available: true, reason: null }
          : {
              available: false,
              reason: `The weather service does not report ${words}; it reports ${said}.`,
            }
    }
    return caps
  }

  /** ScheduleFields validation, then the context checks; the fields, or the 422 answer. */
  private validated(body: any): any {
    if (!isObject(body))
      return invalid([{ field: 'body', message: 'The request body must be a JSON object.' }])
    const errs: FieldError[] = []
    const out: any = {}
    const str = (field: string, v: unknown) => {
      if (typeof v !== 'string') errs.push({ field, message: 'Input should be a valid string.' })
      return typeof v === 'string'
    }
    // name, enabled, days, time, timezone, job, skip_if: pydantic's field order.
    if (!('name' in body)) errs.push({ field: 'name', message: 'This field is required.' })
    else if (str('name', body.name)) {
      out.name = body.name.trim()
      if (out.name.length < 1 || out.name.length > 80)
        errs.push({ field: 'name', message: 'Give the schedule a name of 1 to 80 characters.' })
    }
    out.enabled = body.enabled ?? true
    if (typeof out.enabled !== 'boolean')
      errs.push({
        field: 'enabled',
        message: 'Input should be a valid boolean, unable to interpret input.',
      })
    if (!('days' in body)) errs.push({ field: 'days', message: 'This field is required.' })
    else if (!Array.isArray(body.days))
      errs.push({ field: 'days', message: 'Input should be a valid list.' })
    else if (body.days.every((d: unknown, i: number) => str(`days.${i}`, d))) {
      const days = body.days.map((d: string) => d.trim().toLowerCase())
      const unknown = days.find((d: string) => !(DAYS as readonly string[]).includes(d))
      if (!days.length) errs.push({ field: 'days', message: 'Pick at least one day.' })
      else if (unknown !== undefined)
        errs.push({
          field: 'days',
          message: `${repr(unknown)} is not a day; use mon, tue, wed, thu, fri, sat or sun.`,
        })
      else if (new Set(days).size !== days.length)
        errs.push({ field: 'days', message: 'Each day may appear only once.' })
      else out.days = [...days].sort((a, b) => DAYS.indexOf(a) - DAYS.indexOf(b))
    }
    if (!('time' in body)) errs.push({ field: 'time', message: 'This field is required.' })
    else if (str('time', body.time)) {
      out.time = body.time.trim()
      if (!HHMM.test(out.time))
        errs.push({ field: 'time', message: 'Use 24-hour HH:MM, for example 07:30.' })
    }
    if (body.timezone == null) out.timezone = this.defaultTimezone
    else if (str('timezone', body.timezone)) {
      out.timezone = body.timezone.trim()
      if (!validZone(out.timezone))
        errs.push({
          field: 'timezone',
          message: `${repr(out.timezone)} is not an IANA timezone name, such as Europe/London.`,
        })
    }
    if (!('job' in body)) errs.push({ field: 'job', message: 'This field is required.' })
    else if (!isObject(body.job))
      errs.push({
        field: 'job',
        message: 'Input should be a valid dictionary or instance of JobRef.',
      })
    else {
      const j = body.job
      const blank = (v: unknown) => (typeof v === 'string' ? v.trim() || null : null)
      const zones = Array.isArray(j.zones)
        ? j.zones
            .filter((z: unknown) => typeof z === 'string' && z.trim())
            .map((z: string) => z.trim())
        : []
      out.job = { planning_job_id: blank(j.planning_job_id), zones, pattern: blank(j.pattern) }
      if (!out.job.planning_job_id && !zones.length)
        errs.push({ field: 'job', message: 'Choose a planning job or at least one zone.' })
    }
    const skip = isObject(body.skip_if) ? body.skip_if : {}
    out.skip_if = { raining: skip.raining ?? false, wind_above_ms: skip.wind_above_ms ?? null }
    const wind = out.skip_if.wind_above_ms
    if (wind !== null && typeof wind !== 'number')
      errs.push({ field: 'skip_if.wind_above_ms', message: 'Input should be a valid number.' })
    else if (wind !== null && wind <= 0)
      errs.push({ field: 'skip_if.wind_above_ms', message: 'Input should be greater than 0.' })
    else if (wind !== null && wind > 60)
      errs.push({
        field: 'skip_if.wind_above_ms',
        message: 'Input should be less than or equal to 60.',
      })
    if (errs.length) return invalid(errs)

    // context_errors(): only once the fields themselves are valid.
    const jobId = out.job.planning_job_id
    if (jobId && !this.planningJobs().some((pj) => pj.id === jobId))
      errs.push({
        field: 'job.planning_job_id',
        message: `No planning job has the id ${repr(jobId)}.`,
      })
    if (out.skip_if.raining || out.skip_if.wind_above_ms !== null) {
      const caps = this.skipCapabilities()
      if (out.skip_if.raining && !caps.raining.available)
        errs.push({ field: 'skip_if.raining', message: caps.raining.reason! })
      if (out.skip_if.wind_above_ms !== null && !caps.wind_above_ms.available)
        errs.push({ field: 'skip_if.wind_above_ms', message: caps.wind_above_ms.reason! })
    }
    return errs.length ? invalid(errs) : out
  }

  private expireOpen(now: number) {
    for (const i of this.dueItems) {
      if (OPEN.has(i.status) && Date.parse(i.expires_at_utc) <= now) {
        Object.assign(i, {
          status: 'expired',
          status_at_utc: isoUtc(now),
          note: 'The reminder window passed without the job being started.',
        })
      }
    }
  }

  private dueAction(id: string, action: string, body: any, now: number): MockAnswer {
    let started: any = null
    if (action === 'started') {
      // StartedBody: validated before anything else.
      if (!isObject(body))
        return invalid([{ field: 'body', message: 'The request body must be a JSON object.' }])
      const errs = forbidExtra(body, ['planning_job_id', 'mission_id'])
      if (!('planning_job_id' in body))
        errs.unshift({ field: 'planning_job_id', message: 'This field is required.' })
      else if (typeof body.planning_job_id !== 'string')
        errs.unshift({ field: 'planning_job_id', message: 'Input should be a valid string.' })
      else if (!body.planning_job_id.length)
        errs.unshift({
          field: 'planning_job_id',
          message: 'String should have at least 1 character.',
        })
      if (errs.length) return invalid(errs)
      started = body
    }
    this.expireOpen(now)
    const item = this.dueItems.find((i) => i.id === id)
    if (!item) return { status: 404, payload: { detail: 'Reminder not found.' } }
    const to = { acknowledge: 'acknowledged', skip: 'skipped', started: 'started' }[action]!
    const allowed = action === 'acknowledge' ? new Set(['due']) : OPEN
    let refusal: string | null = allowed.has(item.status)
      ? null
      : `The reminder is ${item.status}, so it cannot be marked ${to}.`
    const job = started ? this.planningJobs().find((pj) => pj.id === started.planning_job_id) : null
    if (!refusal && started) {
      const wanted = item.job?.planning_job_id
      if (wanted && wanted !== started.planning_job_id)
        refusal = `This reminder is for planning job ${wanted}, not ${started.planning_job_id}.`
      else if (!job) refusal = `No planning job has the id ${started.planning_job_id}.`
      else if (job.last_action?.action !== 'start' || job.last_action?.accepted !== true)
        refusal =
          'That planning job has no accepted start; start it from the dashboard first, then mark the reminder started.'
    }
    if (refusal) return { status: 409, payload: { detail: refusal } }
    const note = {
      acknowledge: null,
      skip: 'Skipped by the operator.',
      started: started
        ? `Started by the operator as planning job ${started.planning_job_id}.`
        : null,
    }[action]
    Object.assign(item, { status: to, status_at_utc: isoUtc(now), note })
    if (started)
      item.started = {
        planning_job_id: started.planning_job_id,
        mission_id: started.mission_id ?? job?.mission_id ?? null,
      }
    return { status: 200, payload: item }
  }
}

function isObject(v: unknown): v is Record<string, any> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function forbidExtra(body: Record<string, unknown>, allowed: string[]): FieldError[] {
  return Object.keys(body)
    .filter((k) => !allowed.includes(k))
    .map((k) => ({ field: k, message: 'This field is not accepted here.' }))
}

function invalid(errors: FieldError[]): MockAnswer {
  const fixed = errors.map((e) => ({ field: e.field, message: sentence(e.message) }))
  const detail =
    fixed.length === 1
      ? fixed[0].message
      : `${fixed.length} fields need attention: ${fixed.map((e) => e.field).join(', ')}.`
  return { status: 422, payload: { detail, errors: fixed } }
}
