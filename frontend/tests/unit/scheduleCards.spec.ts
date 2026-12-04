// The Scheduling and History cards: the form checks what the backend checks and puts
// each backend 422 message beside its field; history and weather show what the
// backend recorded or provides, and say so when it has nothing.
import { describe, it, expect, beforeEach, vi } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'

const { api } = vi.hoisted(() => ({
  api: { get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn() },
}))
vi.mock('@/services/api', () => ({ default: api, useApiService: () => api }))

import ScheduleForm from '@/components/planning/ScheduleForm.vue'
import SchedulesCard from '@/components/planning/SchedulesCard.vue'
import HistoryCard from '@/components/planning/HistoryCard.vue'
import WeatherCard from '@/components/planning/WeatherCard.vue'
import { useConfirmStore } from '@/stores/confirm'
import type { ScheduleOptions } from '@/stores/schedules'

const RAIN =
  'The weather service does not report rain; it reports altitude_m, humidity_percent, pressure_hpa, temperature_c.'
const WIND =
  'The weather service does not report wind; it reports altitude_m, humidity_percent, pressure_hpa, temperature_c.'
const OPTIONS: ScheduleOptions = {
  days: ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'],
  skip_if: {
    raining: { available: false, reason: RAIN },
    wind_above_ms: { available: false, reason: WIND },
  },
  due_window_minutes: { value: 60, min: 5, max: 720, default: 60 },
  default_timezone: 'Europe/London',
}
const schedule = (over: Record<string, unknown> = {}) => ({
  id: 's1',
  name: 'Front weekly',
  enabled: true,
  days: ['mon', 'thu'],
  time: '07:30',
  timezone: 'Europe/London',
  job: { planning_job_id: null, zones: ['z1'], pattern: null },
  skip_if: { raining: false, wind_above_ms: null },
  created_at: '2026-11-22T10:00:00+00:00',
  updated_at: '2026-11-22T10:00:00+00:00',
  next_run: {
    utc: '2026-11-23T07:30:00+00:00',
    local: '2026-11-23T07:30:00+00:00',
    timezone: 'Europe/London',
  },
  ...over,
})
const ZONES = [
  { id: 'z1', name: 'Front' },
  { id: 'z2', name: 'Back' },
]
const refusal = (status: number, data: unknown) => ({ response: { status, data } })

beforeEach(() => {
  vi.clearAllMocks()
  setActivePinia(createPinia())
})

describe('ScheduleForm', () => {
  const mountForm = (props: Record<string, unknown> = {}) =>
    mount(ScheduleForm, {
      props: {
        schedule: null,
        options: OPTIONS,
        defaultTimezone: 'Europe/London',
        jobs: [],
        zones: ZONES,
        ...props,
      },
      attachTo: document.body,
    })

  it('checks what the backend checks before sending, and ties each message to its field', async () => {
    const w = mountForm()
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(api.post).not.toHaveBeenCalled()
    expect(w.get('[data-testid="error-name"]').text()).toBe(
      'Give the schedule a name of 1 to 80 characters.'
    )
    expect(w.get('[data-testid="error-days"]').text()).toBe('Pick at least one day.')
    expect(w.get('[data-testid="error-time"]').text()).toBe('Use 24-hour HH:MM, for example 07:30.')
    expect(w.get('[data-testid="error-job"]').text()).toBe(
      'Choose a planning job or at least one zone.'
    )
    const name = w.get('#sf-new-name')
    expect(name.attributes('aria-invalid')).toBe('true')
    expect(name.attributes('aria-describedby')).toBe('sf-new-name-error')
    expect(document.activeElement).toBe(name.element) // the first field that needs attention
    w.unmount()
  })

  it('uses a time input, and a timezone list that holds the backend default, preselected', () => {
    const w = mountForm({ defaultTimezone: 'Etc/GMT+3' })
    expect(w.get('#sf-new-time').attributes('type')).toBe('time')
    const tz = w.get('#sf-new-timezone').element as HTMLSelectElement
    expect(tz.value).toBe('Etc/GMT+3')
    expect([...tz.options].map((o) => o.value)).toContain('Europe/London')
    w.unmount()
  })

  it('shows the skip rules the weather cannot support as disabled, with the reason beside them', () => {
    const w = mountForm()
    const rain = w
      .findAll('input[type="checkbox"]')
      .find((i) => i.element.closest('label')?.textContent?.includes('raining'))!
    expect((rain.element as HTMLInputElement).disabled).toBe(true)
    expect(w.get('[data-testid="skip-raining-why"]').text()).toBe(RAIN)
    expect((w.get('#sf-new-wind').element as HTMLInputElement).disabled).toBe(true)
    expect(w.get('#sf-new-wind').attributes('aria-describedby')).toBe('sf-new-wind-why')
    expect(w.get('[data-testid="skip-wind-why"]').text()).toBe(WIND)
    w.unmount()
  })

  it('sends the schedule, then hands back what the backend saved', async () => {
    const saved = schedule()
    api.post.mockResolvedValue({ data: saved })
    const w = mountForm()
    await w.get('#sf-new-name').setValue('  Front weekly ')
    for (const label of ['Thu', 'Mon']) {
      await w
        .findAll('label.choice')
        .find((l) => l.text() === label)!
        .get('input')
        .setValue(true)
    }
    await w.get('#sf-new-time').setValue('07:30')
    await w
      .findAll('label.choice')
      .find((l) => l.text() === 'Front')!
      .get('input')
      .setValue(true)
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(api.post).toHaveBeenCalledWith('/api/v2/schedules', {
      name: 'Front weekly',
      enabled: true,
      days: ['mon', 'thu'],
      time: '07:30',
      timezone: 'Europe/London',
      job: { planning_job_id: null, zones: ['z1'], pattern: null },
      skip_if: { raining: false, wind_above_ms: null },
    })
    expect(w.emitted('saved')![0]).toEqual([saved])
    w.unmount()
  })

  it("puts each of the backend's 422 messages beside its field, and its summary on top", async () => {
    api.put.mockRejectedValue(
      refusal(422, {
        detail: '3 fields need attention: days.0, job.planning_job_id, body.',
        errors: [
          { field: 'days.0', message: 'Input should be a valid string.' },
          { field: 'job.planning_job_id', message: "No planning job has the id 'gone'." },
          { field: 'body', message: 'The request body must be a JSON object.' },
        ],
      })
    )
    const w = mountForm({ schedule: schedule(), jobs: [{ id: 'gone', name: 'Old job' }] })
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(api.put).toHaveBeenCalledWith(
      '/api/v2/schedules/s1',
      expect.objectContaining({ name: 'Front weekly' })
    )
    expect(w.get('[data-testid="error-days"]').text()).toBe('Input should be a valid string.')
    expect(w.get('[data-testid="error-job"]').text()).toBe("No planning job has the id 'gone'.")
    expect(w.get('[data-testid="schedule-form-error"]').text()).toBe(
      'Schedule not saved: 3 fields need attention: days.0, job.planning_job_id, body.'
    )
    expect(w.get('input[value="z1"]').attributes('aria-describedby')).toBe('sf-s1-job-error')
    w.unmount()
  })

  it('a single backend error goes beside its field only, and no answer is said at form level', async () => {
    api.post.mockRejectedValueOnce(
      refusal(422, {
        detail: 'Use 24-hour HH:MM, for example 07:30.',
        errors: [{ field: 'time', message: 'Use 24-hour HH:MM, for example 07:30.' }],
      })
    )
    const w = mountForm({ schedule: null })
    await w.get('#sf-new-name').setValue('A')
    await w
      .findAll('label.choice')
      .find((l) => l.text() === 'Sun')!
      .get('input')
      .setValue(true)
    await w.get('#sf-new-time').setValue('06:00')
    await w
      .findAll('label.choice')
      .find((l) => l.text() === 'Back')!
      .get('input')
      .setValue(true)
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(w.get('[data-testid="error-time"]').text()).toBe('Use 24-hour HH:MM, for example 07:30.')
    expect(w.find('[data-testid="schedule-form-error"]').exists()).toBe(false)

    api.post.mockRejectedValueOnce(new Error('Network Error'))
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(w.get('[data-testid="schedule-form-error"]').text()).toBe(
      'Schedule not saved: no answer from the mower. It is not confirmed.'
    )
    w.unmount()
  })
})

describe('SchedulesCard', () => {
  const answerWith = (schedules: unknown[]) =>
    api.get.mockImplementation(async (url: string) => {
      if (url === '/api/v2/schedules')
        return {
          data: {
            schedules,
            server_time_utc: new Date().toISOString(),
            default_timezone: 'Europe/London',
            statement: 'Schedules remind; they never start the mower.',
          },
        }
      if (url === '/api/v2/schedules/options') return { data: OPTIONS }
      return { data: {} }
    })

  it('lists a schedule with its timezone named and its next reminder in that timezone', async () => {
    answerWith([schedule()])
    const w = mount(SchedulesCard, { props: { jobs: [], zones: ZONES } })
    await flushPromises()
    const text = w.get('[data-testid="schedule-s1"]').text()
    expect(text).toContain('Mon, Thu at 07:30 Europe/London')
    expect(text).toContain('Zones: Front')
    expect(w.get('[data-testid="schedule-next-s1"]').text()).toMatch(
      /^Mon 23 Nov, 07:30 Europe\/London, /
    )
  })

  it('a disabled schedule says it has no next reminder', async () => {
    answerWith([schedule({ enabled: false, next_run: null })])
    const w = mount(SchedulesCard, { props: { jobs: [], zones: ZONES } })
    await flushPromises()
    expect(w.get('[data-testid="schedule-next-s1"]').text()).toBe('None: the schedule is disabled.')
  })

  it('the Enabled box sends PATCH {enabled}; a refusal puts it back and says why', async () => {
    answerWith([schedule()])
    api.patch.mockResolvedValueOnce({ data: schedule({ enabled: false, next_run: null }) })
    const w = mount(SchedulesCard, { props: { jobs: [], zones: ZONES } })
    await flushPromises()
    await w.get('[data-testid="schedule-enabled-s1"]').setValue(false)
    await flushPromises()
    expect(api.patch).toHaveBeenCalledWith('/api/v2/schedules/s1', { enabled: false })
    expect(w.get('[data-testid="schedule-next-s1"]').text()).toBe('None: the schedule is disabled.')

    api.patch.mockRejectedValueOnce(refusal(404, { detail: 'Schedule not found.' }))
    const box = w.get('[data-testid="schedule-enabled-s1"]')
    await box.setValue(true)
    await flushPromises()
    expect((box.element as HTMLInputElement).checked).toBe(false)
    expect(w.get('[role="alert"]').text()).toBe('Not enabled: Schedule not found.')
  })

  it('Delete asks first, then sends DELETE', async () => {
    answerWith([schedule()])
    api.delete.mockResolvedValue({ status: 204 })
    const w = mount(SchedulesCard, { props: { jobs: [], zones: ZONES } })
    await flushPromises()
    await w.get('[data-testid="schedule-delete-s1"]').trigger('click')
    const confirm = useConfirmStore()
    expect(confirm.pending?.title).toBe('Delete "Front weekly"?')
    expect(api.delete).not.toHaveBeenCalled()
    confirm.confirm()
    await flushPromises()
    expect(api.delete).toHaveBeenCalledWith('/api/v2/schedules/s1')
    expect(w.find('[data-testid="schedule-s1"]').exists()).toBe(false)
    expect(w.get('[data-testid="schedules-empty"]').text()).toContain('No schedules yet.')
  })

  it('a failed read says so with Retry, not an empty list', async () => {
    api.get.mockRejectedValue(new Error('Network Error'))
    const w = mount(SchedulesCard, { props: { jobs: [], zones: ZONES } })
    await flushPromises()
    expect(w.get('[data-testid="schedules-error"]').text()).toContain(
      'Schedules not read: no answer from the mower.'
    )
    expect(w.find('[data-testid="schedules-empty"]').exists()).toBe(false)
  })

  it('the reminder window is checked against the backend limits, and its 422 message shown beside it', async () => {
    answerWith([])
    const w = mount(SchedulesCard, { props: { jobs: [], zones: ZONES } })
    await flushPromises()
    await w.get('#due-window-minutes').setValue('2')
    await w.get('[data-testid="due-window"] form').trigger('submit')
    expect(w.get('[data-testid="due-window-error"]').text()).toBe(
      'Enter a whole number of minutes from 5 to 720.'
    )
    expect(api.put).not.toHaveBeenCalled()
    api.put.mockRejectedValueOnce(
      refusal(422, {
        detail: 'x',
        errors: [
          { field: 'due_window_minutes', message: 'Input should be less than or equal to 720.' },
        ],
      })
    )
    await w.get('#due-window-minutes').setValue('90')
    await w.get('[data-testid="due-window"] form').trigger('submit')
    await flushPromises()
    expect(api.put).toHaveBeenCalledWith('/api/v2/schedules/settings', { due_window_minutes: 90 })
    expect(w.get('[data-testid="due-window-error"]').text()).toBe(
      'Input should be less than or equal to 720.'
    )
  })
})

describe('HistoryCard', () => {
  const run = (over: Record<string, unknown> = {}) => ({
    id: 'r1',
    mission_id: 'm1',
    mission_name: 'Front',
    planning_job_id: 'j1',
    planning_job_name: 'Front lawn',
    zones: ['z1'],
    pattern: null,
    pattern_note: 'not recorded',
    started_at_utc: '2026-11-21T09:00:00+00:00',
    ended_at_utc: '2026-11-21T09:42:10+00:00',
    duration_s: 2530,
    outcome: 'aborted',
    reason: 'estop',
    reason_detail: 'Emergency stop (tractor_api).',
    waypoints_total: 40,
    waypoints_reached: 12,
    completion_percentage: 30,
    distance_m: null,
    distance_note: 'not reported by navigation',
    ...over,
  })
  const page = (items: unknown[], total = items.length, offset = 0, running = true) => ({
    data: {
      items,
      total,
      limit: 20,
      offset,
      recorder: { running, method: 'polling', interval_s: 2 },
    },
  })

  it('no runs yet: says so, and how runs are recorded', async () => {
    api.get.mockResolvedValue(page([]))
    const w = mount(HistoryCard, { props: { zones: ZONES } })
    await flushPromises()
    expect(w.get('[data-testid="history-empty"]').text()).toBe(
      'No finished runs recorded yet. A run appears here when a mission ends.'
    )
    expect(w.get('[data-testid="history-recorder"]').text()).toContain('every 2 s')
  })

  it('a stopped recorder is said, not hidden', async () => {
    api.get.mockResolvedValue(page([], 0, 0, false))
    const w = mount(HistoryCard, { props: { zones: ZONES } })
    await flushPromises()
    expect(w.get('[data-testid="history-recorder"]').text()).toBe(
      'The recorder is not running, so finished runs are not being recorded.'
    )
  })

  it('a run: outcome and reason in words, pattern "not recorded", distance "not reported"', async () => {
    api.get.mockResolvedValue(
      page([
        run(),
        run({
          id: 'r2',
          zones: null,
          outcome: 'completed',
          reason: null,
          reason_detail: null,
          waypoints_reached: 40,
          completion_percentage: 100,
          distance_m: 812.4,
        }),
      ])
    )
    const w = mount(HistoryCard, { props: { zones: ZONES } })
    await flushPromises()
    const row = w.get('[data-testid="history-r1"]')
    expect(row.text()).toContain('Front lawn')
    expect(row.get('[data-label="Duration"]').text()).toBe('42 min 10 s')
    expect(row.get('[data-label="Zones"]').text()).toBe('Front')
    expect(row.get('[data-label="Pattern"]').text()).toBe('not recorded')
    expect(row.get('[data-label="Distance"]').text()).toBe('not reported')
    const outcome = w.get('[data-testid="history-outcome-r1"]').text()
    expect(outcome).toContain('Stopped before the end')
    expect(outcome).toContain('12 of 40 waypoints (30 %)')
    expect(outcome).toContain('Paused by the E-stop.')
    expect(outcome).toContain('Emergency stop (tractor_api).')
    expect(outcome).not.toContain('estop')
    const second = w.get('[data-testid="history-r2"]')
    expect(second.get('[data-label="Zones"]').text()).toBe('not recorded')
    expect(second.get('[data-label="Distance"]').text()).toBe('812 m')
  })

  it('pages with Previous and Next, and says which runs are shown', async () => {
    const twenty = Array.from({ length: 20 }, (_, i) => run({ id: `r${i}` }))
    api.get.mockResolvedValueOnce(page(twenty, 45))
    const w = mount(HistoryCard, { props: { zones: ZONES } })
    await flushPromises()
    expect(w.get('[data-testid="history-range"]').text()).toBe('1–20 of 45')
    expect((w.get('[data-testid="history-prev"]').element as HTMLButtonElement).disabled).toBe(true)
    api.get.mockResolvedValueOnce(page(twenty, 45, 20))
    await w.get('[data-testid="history-next"]').trigger('click')
    await flushPromises()
    expect(api.get).toHaveBeenLastCalledWith('/api/v2/history/jobs?limit=20&offset=20')
    expect(w.get('[data-testid="history-range"]').text()).toBe('21–40 of 45')
    api.get.mockResolvedValueOnce(page(twenty.slice(0, 5), 45, 40))
    await w.get('[data-testid="history-next"]').trigger('click')
    await flushPromises()
    expect(w.get('[data-testid="history-range"]').text()).toBe('41–45 of 45')
    expect((w.get('[data-testid="history-next"]').element as HTMLButtonElement).disabled).toBe(true)
  })

  it('a failed read is an error with Retry', async () => {
    api.get.mockRejectedValueOnce(
      refusal(500, {
        detail: 'job_history_v2.json is not valid JSON; repair or remove it, then retry.',
      })
    )
    const w = mount(HistoryCard, { props: { zones: ZONES } })
    await flushPromises()
    expect(w.get('[data-testid="history-error"]').text()).toContain(
      'Job history not read: job_history_v2.json is not valid JSON'
    )
    api.get.mockResolvedValueOnce(page([]))
    await w.get('[data-testid="history-error"] button').trigger('click')
    await flushPromises()
    expect(w.find('[data-testid="history-empty"]').exists()).toBe(true)
  })
})

describe('WeatherCard', () => {
  const PROVIDES_NOTE = 'No rain, wind or forecast source is configured.'
  const answerWith = (
    current: unknown,
    advice: unknown = { advice: 'proceed', reasons: [], available: true, simulated: false }
  ) =>
    api.get.mockImplementation(async (url: string) => ({
      data: url === '/api/v2/weather/current' ? current : advice,
    }))

  it('not available: says so with the backend reason, and no readings', async () => {
    answerWith(
      {
        source: 'unavailable',
        temperature_c: null,
        available: false,
        reason: 'No temperature, humidity or pressure reading is available.',
        simulated: false,
        provides: { temperature: false },
        provides_note: PROVIDES_NOTE,
      },
      { advice: 'insufficient-data', reasons: ['no-sensor-data'], available: false }
    )
    const w = mount(WeatherCard)
    await flushPromises()
    const na = w.get('[data-testid="weather-unavailable"]').text()
    expect(na).toContain('Not available')
    expect(na).toContain('No temperature, humidity or pressure reading is available.')
    expect(w.find('[data-testid="weather-readings"]').exists()).toBe(false)
    expect(w.find('[data-testid="advice-value"]').exists()).toBe(false)
    expect(w.get('[data-testid="weather-note"]').text()).toContain(PROVIDES_NOTE)
  })

  it('available: only what `provides` says, a real reading not marked simulated', async () => {
    answerWith({
      source: 'bme280',
      temperature_c: 11,
      humidity_percent: null,
      pressure_hpa: 1001,
      available: true,
      reason: null,
      simulated: false,
      provides: {
        temperature: true,
        humidity: false,
        pressure: true,
        rain: false,
        wind: false,
        forecast: false,
      },
      provides_note: PROVIDES_NOTE,
    })
    const w = mount(WeatherCard)
    await flushPromises()
    const text = w.get('[data-testid="weather-readings"]').text()
    expect(text).toContain('Temperature')
    expect(text).toContain('Pressure1001 hPa')
    expect(text).not.toContain('Humidity')
    expect(w.find('[data-testid="weather-simulated"]').exists()).toBe(false)
    expect(w.get('[data-testid="advice-value"]').text()).toBe('Proceed')
    expect(w.text()).not.toMatch(/forecast:|rain:|wind:/i)
  })

  it('a simulated reading is marked Simulated', async () => {
    answerWith({
      source: 'bme280',
      temperature_c: 22.3,
      humidity_percent: 56,
      pressure_hpa: 1013.5,
      available: true,
      reason: null,
      simulated: true,
      provides: { temperature: true, humidity: true, pressure: true },
      provides_note: PROVIDES_NOTE,
    })
    const w = mount(WeatherCard)
    await flushPromises()
    expect(w.get('[data-testid="weather-simulated"]').text()).toBe('Simulated')
  })

  it('an answer without `available` is not taken as a reading', async () => {
    answerWith({ source: 'bme280', temperature_c: 22.3 })
    const w = mount(WeatherCard)
    await flushPromises()
    expect(w.get('[data-testid="weather-unavailable"]').text()).toContain('Not available')
  })

  it('no answer is an error with Retry', async () => {
    api.get.mockRejectedValue(new Error('Network Error'))
    const w = mount(WeatherCard)
    await flushPromises()
    expect(w.get('[data-testid="weather-error"]').text()).toContain(
      'Weather not read: no answer from the mower.'
    )
  })
})
