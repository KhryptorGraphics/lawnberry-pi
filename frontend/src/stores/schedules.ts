import { defineStore } from 'pinia'
import { ref } from 'vue'
import apiService from '@/services/api'
import { failureMessage } from '@/utils/apiError'

// backend/src/api/routers/schedules.py, backend/src/models/schedule.py.
// Schedules remind; they never start the mower. This store only READS the due
// reminders and records the operator's answer (acknowledge, skip, started). It
// has no start, resume or motion call of any kind, and nothing here is wired to
// a timer that could start one: the poll below reads GET /schedules/due only.
export const SCHEDULES_STATEMENT = 'Schedules remind; they never start the mower.'

export type DueStatus = 'due' | 'acknowledged' | 'started' | 'skipped' | 'expired' | 'missed'

export interface ScheduleJob {
  planning_job_id: string | null
  zones: string[]
  pattern: string | null
}

export interface Schedule {
  id: string
  name: string
  enabled: boolean
  days: string[]
  time: string
  timezone: string
  job: ScheduleJob
  skip_if: { raining: boolean; wind_above_ms: number | null }
  created_at: string
  updated_at: string
  /** null while disabled. */
  next_run: { utc: string; local: string; timezone: string } | null
}

/** GET /schedules/options */
export interface ScheduleOptions {
  days: string[]
  skip_if: Record<'raining' | 'wind_above_ms', { available: boolean; reason: string | null }>
  due_window_minutes: { value: number; min: number; max: number; default: number }
  default_timezone: string
}

export interface DueItem {
  id: string
  schedule_id: string
  schedule_name: string
  job: ScheduleJob
  due_at_utc: string
  /** ISO with the schedule's own offset: characters 11-16 are its local HH:MM. */
  due_at_local: string
  timezone: string
  expires_at_utc: string
  status: DueStatus
  status_at_utc: string
  note: string | null
  /** Set once the operator's start was recorded. */
  started?: { planning_job_id: string; mission_id: string | null } | null
}

export const DUE_STATUS_WORDS: Record<DueStatus, string> = {
  due: 'Due',
  acknowledged: 'Acknowledged',
  started: 'Started',
  skipped: 'Skipped',
  expired: 'Expired',
  missed: 'Missed',
}

/** "Front lawn is due (07:30 Europe/London)" */
export const dueSentence = (item: DueItem) =>
  `${item.schedule_name} is due (${item.due_at_local.slice(11, 16)} ${item.timezone})`

/** "Mon 23 Nov, 07:30 Europe/London": an instant in the schedule's own timezone, named. */
export function inZone(utc: string, tz: string): string {
  try {
    // Assembled from the parts: ICU versions punctuate the joined text differently ("Mon, 23 Nov"
    // vs "Mon 23 Nov"), and the browser's ICU decides which one a user would see.
    const parts = new Intl.DateTimeFormat('en-GB', {
      weekday: 'short',
      day: 'numeric',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
      timeZone: tz,
    }).formatToParts(new Date(utc))
    const part = (type: Intl.DateTimeFormatPartTypes) =>
      parts.find((p) => p.type === type)?.value ?? ''
    const date = `${part('weekday')} ${part('day')} ${part('month')}`
    return `${date}, ${part('hour')}:${part('minute')} ${tz}`
  } catch {
    return `${utc} (UTC)`
  }
}

const rtf = new Intl.RelativeTimeFormat('en', { numeric: 'auto' })
/** "in 3 hours", "tomorrow", "12 minutes ago", measured against `nowMs`. */
export function relativeTo(utc: string, nowMs: number): string {
  const min = Math.round((Date.parse(utc) - nowMs) / 60000)
  if (Math.abs(min) < 90) return rtf.format(min, 'minute')
  const h = Math.round(min / 60)
  return Math.abs(h) < 36 ? rtf.format(h, 'hour') : rtf.format(Math.round(h / 24), 'day')
}

const DUE_URL = '/api/v2/schedules/due'
const DEFAULT_POLL_S = 15

export const useSchedulesStore = defineStore('schedules', () => {
  /** Open reminders (due or acknowledged), newest first. */
  const due = ref<DueItem[]>([])
  /** The last 50 reminders in any status, newest first. */
  const history = ref<DueItem[]>([])
  const loaded = ref(false)
  const error = ref<string | null>(null)
  /** What the banner's live region says; changes only when a new reminder becomes due. */
  const announcement = ref('')
  const announced = new Set<string>()

  let timer: ReturnType<typeof setTimeout> | null = null
  let inFlight = false
  let running = false
  let intervalMs = DEFAULT_POLL_S * 1000

  function announceNew() {
    const fresh = due.value.filter((i) => i.status === 'due' && !announced.has(i.id))
    if (!fresh.length) return
    fresh.forEach((i) => announced.add(i.id))
    announcement.value = fresh.map(dueSentence).join('. ')
  }

  function schedule() {
    if (timer) clearTimeout(timer)
    timer = running && !document.hidden ? setTimeout(() => void poll(), intervalMs) : null
  }

  /** One read of the reminders. A second call while one is in flight does nothing. */
  async function poll() {
    if (inFlight || document.hidden) return
    inFlight = true
    try {
      const { data } = await apiService.get<{
        due?: DueItem[]
        history?: DueItem[]
        poll_interval_s?: number
      }>(DUE_URL)
      due.value = Array.isArray(data?.due) ? data.due : []
      history.value = Array.isArray(data?.history) ? data.history : []
      const s = Number(data?.poll_interval_s)
      intervalMs = (Number.isFinite(s) && s > 0 ? s : DEFAULT_POLL_S) * 1000
      error.value = null
      announceNew()
    } catch (e) {
      error.value = failureMessage(e, 'Reminders could not be read')
    } finally {
      inFlight = false
      loaded.value = true
      schedule()
    }
  }

  function onVisibility() {
    if (document.hidden)
      schedule() // clears the timer: no polling in a hidden tab
    else void poll()
  }

  function start() {
    if (running) return
    running = true
    document.addEventListener('visibilitychange', onVisibility)
    void poll()
  }

  function stop() {
    running = false
    document.removeEventListener('visibilitychange', onVisibility)
    if (timer) clearTimeout(timer)
    timer = null
  }

  /** Put the backend's answer for one reminder in place, without waiting for the next poll. */
  function apply(item: DueItem) {
    const open = item.status === 'due' || item.status === 'acknowledged'
    due.value = open
      ? due.value.map((i) => (i.id === item.id ? item : i))
      : due.value.filter((i) => i.id !== item.id)
    history.value = history.value.map((i) => (i.id === item.id ? item : i))
  }

  /** POST one transition; null when done, else the sentence to show. */
  async function answer(
    id: string,
    action: string,
    what: string,
    body?: object
  ): Promise<string | null> {
    try {
      const { data } = await apiService.post<DueItem>(
        `${DUE_URL}/${encodeURIComponent(id)}/${action}`,
        body
      )
      if (data && typeof data === 'object' && 'status' in data) apply(data)
      return null
    } catch (e) {
      void poll() // the reminder may have moved on (expired, answered elsewhere)
      return failureMessage(e, what)
    }
  }

  const acknowledge = (id: string) => answer(id, 'acknowledge', 'Not acknowledged')
  const skip = (id: string) => answer(id, 'skip', 'Not skipped')
  /** Records that the operator started this job; the backend checks the job's accepted start. */
  const markStarted = (id: string, planningJobId: string, missionId: string | null) =>
    answer(id, 'started', 'The job started, but the reminder was not marked started', {
      planning_job_id: planningJobId,
      mission_id: missionId,
    })

  return {
    due,
    history,
    loaded,
    error,
    announcement,
    start,
    stop,
    poll,
    acknowledge,
    skip,
    markStarted,
  }
})
