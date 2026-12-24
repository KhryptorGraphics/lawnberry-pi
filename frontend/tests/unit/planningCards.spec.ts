// Planning shows what the backend returns, or says plainly that it has nothing:
// no seeded jobs, no invented history, no pattern percentages. Start, resume
// and stop go through the lifecycle routes, and a refusal is shown, not hidden.
// A due reminder is started only by the operator's Start press, through the
// same route; the reminder is marked started only after the backend accepted.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount, flushPromises, type VueWrapper } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'
import { makeTractorState } from './helpers/tractorFixtures'

const { apiMock, routerPush, mapConfig, navMock, routeQuery } = vi.hoisted(() => ({
  apiMock: {
    get: vi.fn(),
    post: vi.fn(),
    put: vi.fn(),
    patch: vi.fn(),
    delete: vi.fn(),
  },
  routerPush: vi.fn(),
  mapConfig: { current: null as Record<string, unknown> | null },
  navMock: { status: vi.fn(), startAutonomous: vi.fn() },
  routeQuery: { current: {} as Record<string, string> },
}))

vi.mock('@/services/api', () => ({
  useApiService: () => apiMock,
  startAutonomous: navMock.startAutonomous,
  getNavigationStatus: navMock.status,
  getTractorState: vi.fn().mockResolvedValue(null),
  emergencyStop: vi.fn(),
  clearEmergencyStop: vi.fn(),
  tractorLeftLever: vi.fn(),
  tractorRightLever: vi.fn(),
  tractorThrottle: vi.fn(),
  tractorBlade: vi.fn(),
  tractorStopEngine: vi.fn(),
  tractorAuthorize: vi.fn(),
  telemetryApi: { getCurrent: vi.fn() },
  default: apiMock,
}))

vi.mock('@/services/websocket', async () => {
  const { ref } = await import('vue')
  return {
    useWebSocket: () => ({
      connected: ref(false),
      connect: vi.fn(async () => {
        /* no-op */
      }),
      subscribe: vi.fn(() => vi.fn()),
      unsubscribe: vi.fn(),
    }),
  }
})

vi.mock('vue-router', () => ({
  useRouter: () => ({ push: routerPush }),
  useRoute: () => ({ query: routeQuery.current }),
}))

vi.mock('@/stores/map', () => ({
  useMapStore: () => ({
    get configuration() {
      return mapConfig.current
    },
    loadConfiguration: vi.fn(async () => {
      /* no-op */
    }),
  }),
}))

import * as api from '@/services/api'
import PlanningView from '@/views/PlanningView.vue'
import JobsCard from '@/components/planning/JobsCard.vue'
import SchedulesCard from '@/components/planning/SchedulesCard.vue'
import ZonesCard from '@/components/planning/ZonesCard.vue'
import PatternsCard from '@/components/planning/PatternsCard.vue'
import { useConfirmStore } from '@/stores/confirm'
import { useTractorStore } from '@/stores/tractor'
import { useToastStore } from '@/stores/toast'

let wrapper: VueWrapper | null = null

const NAV_IDLE = {
  mode: 'idle',
  active: false,
  mission_id: null,
  mission_status: null,
  completion_percentage: 0,
}
const navRunning = (status = 'running', id = 'm') => ({
  mode: 'autonomous',
  active: true,
  mission_id: id,
  mission_status: status,
  completion_percentage: 0,
})

const job = (over: Record<string, unknown> = {}) => ({
  id: 'j1',
  name: 'Front lawn',
  zones: ['z1'],
  priority: 1,
  enabled: true,
  created_at: '2026-11-22T00:00:00Z',
  ...over,
})

// The shapes the real routers answer (schedules.py, history.py, weather.py).
const reminder = (over: Record<string, unknown> = {}) => ({
  id: 'd1',
  schedule_id: 's1',
  schedule_name: 'Front weekly',
  job: { planning_job_id: 'j1', zones: [], pattern: null },
  due_at_utc: '2026-11-23T07:30:00+00:00',
  due_at_local: '2026-11-23T07:30:00+00:00',
  timezone: 'UTC',
  expires_at_utc: '2026-11-23T08:30:00+00:00',
  status: 'due',
  status_at_utc: '2026-11-23T07:30:05+00:00',
  note: null,
  started: null,
  ...over,
})
const WEATHER = {
  source: 'bme280',
  temperature_c: 21.5,
  humidity_percent: 60,
  pressure_hpa: 1010,
  available: true,
  reason: null,
  simulated: true,
  provides: {
    temperature: true,
    humidity: true,
    pressure: true,
    rain: false,
    wind: false,
    forecast: false,
  },
  provides_note: 'No rain, wind or forecast source is configured.',
}
const backend = {
  due: [] as unknown[],
  history: {
    items: [] as unknown[],
    total: 0,
    limit: 20,
    offset: 0,
    recorder: { running: true, method: 'polling', interval_s: 2 },
  },
}

async function mountView(
  jobs: unknown[] = [],
  tractor: Parameters<typeof makeTractorState>[0] = {}
) {
  apiMock.get.mockImplementation(async (url: string) => {
    if (url === '/api/v2/planning/jobs') return { data: jobs }
    if (url === '/api/v2/weather/current') return { data: WEATHER }
    if (url === '/api/v2/weather/planning-advice')
      return { data: { advice: 'proceed', reasons: [], available: true, simulated: true } }
    if (url === '/api/v2/schedules/due')
      return { data: { due: backend.due, history: backend.due, poll_interval_s: 15 } }
    if (url === '/api/v2/schedules')
      return {
        data: {
          schedules: [],
          server_time_utc: '2026-11-22T12:00:00+00:00',
          default_timezone: 'UTC',
          statement: 'Schedules remind; they never start the mower.',
        },
      }
    if (url === '/api/v2/schedules/options')
      return {
        data: {
          days: ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'],
          skip_if: {
            raining: {
              available: false,
              reason:
                'The weather service does not report rain; it reports altitude_m, humidity_percent, pressure_hpa, temperature_c.',
            },
            wind_above_ms: {
              available: false,
              reason:
                'The weather service does not report wind; it reports altitude_m, humidity_percent, pressure_hpa, temperature_c.',
            },
          },
          due_window_minutes: { value: 60, min: 5, max: 720, default: 60 },
          default_timezone: 'UTC',
        },
      }
    if (url.startsWith('/api/v2/history/jobs')) return { data: backend.history }
    return { data: {} }
  })
  const pinia = createPinia()
  setActivePinia(pinia)
  const state = makeTractorState({
    authorized: true,
    engine: 'running',
    engine_running: true,
    ...tractor,
  })
  vi.mocked(api.getTractorState).mockResolvedValue(state)
  useTractorStore().state = state
  wrapper = mount(PlanningView, { global: { plugins: [pinia] } })
  await flushPromises()
  return wrapper
}

const clickTab = async (label: string) => {
  const tab = wrapper!.findAll('.tab-button').find((b) => b.text().trim() === label)
  if (!tab) throw new Error(`tab "${label}" not found`)
  await tab.trigger('click')
  await flushPromises()
}

describe('PlanningView', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    apiMock.post.mockResolvedValue({ data: {} })
    apiMock.delete.mockResolvedValue({ data: {} })
    navMock.status.mockResolvedValue(NAV_IDLE)
    navMock.startAutonomous.mockResolvedValue({
      status: 'started',
      mode: 'autonomous',
      mission_id: 'm',
    })
    mapConfig.current = null
  })
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
  })

  describe('shows only what the backend returned', () => {
    it('has no seeded jobs: an empty backend list is an empty state', async () => {
      await mountView([])
      const text = wrapper!.findComponent(JobsCard).text()
      expect(text).not.toContain('Front Lawn Weekly')
      expect(text).not.toContain('Back Lawn Maintenance')
      expect(wrapper!.get('[data-testid="jobs-empty"]').text()).toContain('The mower holds no jobs')
    })

    it("lists the backend's jobs", async () => {
      navMock.status.mockResolvedValue(navRunning('paused'))
      await mountView([
        job(),
        job({ id: 'j2', name: 'Back lawn', status: 'paused', mission_id: 'm' }),
      ])
      const text = wrapper!.findComponent(JobsCard).text()
      expect(text).toContain('Front lawn')
      expect(text).toContain('Back lawn')
      expect(text).toContain('Paused')
    })

    it('says so when the jobs cannot be loaded, instead of leaving old data on screen', async () => {
      apiMock.get.mockRejectedValue(new Error('Network Error'))
      const pinia = createPinia()
      setActivePinia(pinia)
      wrapper = mount(PlanningView, { global: { plugins: [pinia] } })
      await flushPromises()
      expect(wrapper.get('[data-testid="jobs-error"]').text()).toContain('no answer from the mower')
    })

    it('job history is what the backend recorded: none yet is said, with how runs are recorded', async () => {
      await mountView([])
      expect(wrapper!.find('[data-testid="history-card"]').exists()).toBe(false) // its own tab
      await clickTab('History')
      expect(apiMock.get).toHaveBeenCalledWith('/api/v2/history/jobs?limit=20&offset=0')
      expect(wrapper!.get('[data-testid="history-empty"]').text()).toContain(
        'No finished runs recorded yet. A run appears here when a mission ends.'
      )
      expect(wrapper!.get('[data-testid="history-recorder"]').text()).toContain(
        'checking the mission every 2 s'
      )
      expect(wrapper!.text()).not.toContain('Full Property Mow')
    })

    it('schedules: the plain statement, and an empty list that says what a schedule does', async () => {
      await mountView([])
      await clickTab('Scheduling')
      const card = wrapper!.findComponent(SchedulesCard)
      expect(card.get('[data-testid="schedules-statement"]').text()).toContain(
        'Schedules remind; they never start the mower.'
      )
      expect(card.get('[data-testid="schedules-empty"]').text()).toContain('No schedules yet.')
      expect(card.get('[data-testid="schedules-empty"]').text()).toContain(
        'nothing moves until you press Start'
      )
      expect(card.get('[data-testid="due-history-empty"]').text()).toContain('No reminders yet.')
      expect(wrapper!.text()).not.toContain('Weekly Full Property')
    })

    it('patterns are only what the planner lists, with no percentages', async () => {
      await mountView([])
      const base = apiMock.get.getMockImplementation()!
      apiMock.get.mockImplementation(async (url: string) =>
        url === '/api/v2/coverage/patterns'
          ? {
              data: {
                patterns: [
                  {
                    id: 'serpentine',
                    name: 'Parallel passes (serpentine)',
                    available: true,
                    used_by_missions: true,
                    previewable: true,
                    parameters: [],
                  },
                ],
                unsupported_parameters: [],
                note: '',
              },
            }
          : base(url)
      )
      await clickTab('Patterns')
      const patterns = wrapper!.findComponent(PatternsCard)
      expect(patterns.findAll('[data-testid^="pattern-"][class~="t-sub"]')).toHaveLength(1)
      expect(patterns.get('[data-testid="pattern-serpentine-missions"]').text()).toBe(
        'Every mission uses this pattern.'
      )
      expect(patterns.get('[data-testid="patterns-recorded"]').text()).toContain(
        'not available yet'
      )
      expect(patterns.text()).not.toMatch(/\d+%/)
    })

    it('shows only the weather the backend provides, marked simulated, and no invented ground conditions', async () => {
      await mountView([])
      await clickTab('Scheduling')
      const readings = wrapper!.get('[data-testid="weather-readings"]').text()
      expect(readings).toContain('21.5 °C')
      expect(readings).toContain('60 %')
      expect(readings).toContain('1010 hPa')
      expect(wrapper!.get('[data-testid="weather-simulated"]').text()).toBe('Simulated')
      expect(wrapper!.get('[data-testid="weather-note"]').text()).toContain(
        'No rain, wind or forecast source'
      )
      expect(wrapper!.text()).not.toContain('Ground conditions')
      expect(wrapper!.text()).not.toContain('Partly Cloudy')
      expect(wrapper!.text()).not.toContain('2 days ago')
    })

    it('renders map zones via ZonesCard', async () => {
      mapConfig.current = {
        mowing_zones: [
          {
            id: 'z1',
            name: 'Front Lawn',
            zone_type: 'mowing',
            priority: 9,
            polygon: [
              { latitude: 0, longitude: 0 },
              { latitude: 0, longitude: 0.001 },
              { latitude: 0.001, longitude: 0.001 },
            ],
          },
        ],
      }
      await mountView([])
      await clickTab('Zones')
      expect(wrapper!.findComponent(ZonesCard).text()).toContain('Front Lawn')
    })

    it('still offers the whole lawn once a mowing zone is drawn', async () => {
      const polygon = [
        { latitude: 0, longitude: 0 },
        { latitude: 0, longitude: 0.001 },
        { latitude: 0.001, longitude: 0.001 },
      ]
      mapConfig.current = {
        boundary_zone: { id: 'yard', name: 'Mowing Boundary', zone_type: 'boundary', polygon },
        mowing_zones: [{ id: 'z1', name: 'Front Lawn', zone_type: 'mow', polygon }],
      }
      await mountView([])
      await clickTab('Zones')
      const zones = wrapper!.findComponent(ZonesCard)
      expect(zones.props('zones').map((z) => [z.id, z.name])).toEqual([
        ['z1', 'Front Lawn'],
        ['yard', 'Mowing Boundary (whole lawn)'],
      ])
    })
  })

  describe('starting', () => {
    it("refuses while the engine is not running, with the backend's words, and sends nothing", async () => {
      await mountView([job()], { engine: 'off', engine_running: false })
      const reason =
        'Cannot start: the engine is not running (start it with the key first).'
      expect(wrapper!.get('[data-testid="quick-why"]').text()).toBe(reason)
      expect(
        (wrapper!.get('[data-testid="quick-mow"]').element as HTMLButtonElement).disabled
      ).toBe(true)
      expect(wrapper!.get('[data-testid="jobs-start-why"]').text()).toBe(reason)
      const start = wrapper!.findAll('button').find((b) => b.text() === 'Start')!
      expect((start.element as HTMLButtonElement).disabled).toBe(true)
      expect(apiMock.post).not.toHaveBeenCalled()
    })

    it('does not mark a job running when the backend answered 200 with a rejected autonomy result', async () => {
      await mountView([job()])
      apiMock.post.mockResolvedValue({
        data: {
          job: job({ status: 'running' }), // the backend writes this even when it refused
          autonomy: {
            status: 'rejected',
            mode: 'idle',
            mission_id: null,
            detail: 'Emergency stop active - clear it before starting a mission.',
          },
        },
      })
      await wrapper!
        .findAll('button')
        .find((b) => b.text() === 'Start')!
        .trigger('click')
      await flushPromises()

      expect(apiMock.post).toHaveBeenCalledWith('/api/v2/planning/jobs/j1/start')
      expect(
        useToastStore().toasts.some((t) =>
          t.message.includes('Job not started: Emergency stop active')
        )
      ).toBe(true)
      expect(wrapper!.findComponent(JobsCard).text()).not.toContain('Running')
    })

    it('announces a run only after the navigation status says it is running', async () => {
      await mountView([job()])
      navMock.status.mockResolvedValue(navRunning())
      apiMock.post.mockResolvedValue({
        data: { job: job({ status: 'running' }), autonomy: { status: 'started', mission_id: 'm' } },
      })
      await wrapper!
        .findAll('button')
        .find((b) => b.text() === 'Start')!
        .trigger('click')
      await flushPromises()
      expect(navMock.status).toHaveBeenCalled()
      expect(useToastStore().toasts.some((t) => t.message === 'Job is running')).toBe(true)
    })

    it('says the mission failed with no reason, when the run never starts', async () => {
      await mountView([job()])
      navMock.status.mockResolvedValue({
        mode: 'idle',
        active: false,
        mission_id: null,
        mission_status: 'failed',
        completion_percentage: 0,
      })
      apiMock.post.mockResolvedValue({
        data: { job: job(), autonomy: { status: 'started', mission_id: 'm' } },
      })
      await wrapper!
        .findAll('button')
        .find((b) => b.text() === 'Start')!
        .trigger('click')
      await flushPromises()
      expect(useToastStore().toasts.some((t) => t.message.includes('does not say why'))).toBe(true)
    })

    it('Quick Mow shows the backend refusal instead of "started"', async () => {
      await mountView([])
      navMock.startAutonomous.mockResolvedValue({
        status: 'rejected',
        mode: 'idle',
        mission_id: null,
        detail: 'Emergency stop active - clear it before starting a mission.',
      })
      await wrapper!.get('[data-testid="quick-mow"]').trigger('click')
      await flushPromises()
      expect(
        useToastStore().toasts.some((t) =>
          t.message.startsWith('Not started: Emergency stop active')
        )
      ).toBe(true)
      expect(useToastStore().toasts.some((t) => t.message.includes('mowing is running'))).toBe(
        false
      )
    })
  })

  describe('a paused job', () => {
    const paused = () => [job({ status: 'paused', mission_id: 'm' })]
    beforeEach(() => navMock.status.mockResolvedValue(navRunning('paused')))

    it('says it is paused by the E-stop while the latch is set, and that resume goes back to where it stopped', async () => {
      await mountView(paused(), { emergency_stop_active: true })
      const note = wrapper!.get('[data-testid="job-j1-paused"]').text()
      expect(note).toContain('Paused by E-stop')
      expect(note).toContain('drives back to the waypoint it stopped at')
    })

    it('asks first when resuming, and posts only after the operator agrees', async () => {
      await mountView(paused())
      const confirm = useConfirmStore()
      apiMock.post.mockResolvedValue({
        data: {
          job: job({ status: 'running' }),
          autonomy: { status: 'running', mode: 'autonomous', mission_id: 'm' },
        },
      })

      await wrapper!
        .findAll('button')
        .find((b) => b.text().startsWith('Resume'))!
        .trigger('click')
      await flushPromises()
      expect(confirm.pending?.title).toBe('Resume from where it stopped?')
      expect(confirm.pending?.message).toContain(
        'straight line back to the waypoint it stopped at, with the blade off'
      )
      expect(apiMock.post).not.toHaveBeenCalled()

      confirm.confirm()
      await flushPromises()
      expect(apiMock.post).toHaveBeenCalledWith('/api/v2/planning/jobs/j1/resume')
    })

    it('does not mark it running when the backend refuses the resume', async () => {
      await mountView(paused())
      const confirm = useConfirmStore()
      apiMock.post.mockResolvedValue({
        data: {
          job: job({ status: 'running' }),
          autonomy: {
            status: 'rejected',
            mode: 'paused',
            mission_id: 'm',
            detail: 'Emergency stop active - clear it before resuming a mission.',
          },
        },
      })
      await wrapper!
        .findAll('button')
        .find((b) => b.text().startsWith('Resume'))!
        .trigger('click')
      await flushPromises()
      confirm.confirm()
      await flushPromises()
      expect(
        useToastStore().toasts.some((t) =>
          t.message.includes('Job not resumed: Emergency stop active')
        )
      ).toBe(true)
    })

    it('blocks Resume while the E-stop is latched', async () => {
      await mountView(paused(), { emergency_stop_active: true })
      const resume = wrapper!.findAll('button').find((b) => b.text().startsWith('Resume'))!
      expect((resume.element as HTMLButtonElement).disabled).toBe(true)
    })
  })

  describe("a job's status is read from what the mower is doing, not from the job record", () => {
    it('a refused start does not show as running, even though the backend wrote "running" into the record', async () => {
      // The record says running (the backend writes that before it knows), but there is no mission.
      await mountView([job({ status: 'running', mission_id: null })])
      const text = wrapper!.findComponent(JobsCard).text()
      expect(text).toContain('Not running')
      expect(text).not.toContain('% complete')
      expect(wrapper!.findAll('button').some((b) => b.text() === 'Start')).toBe(true) // and it can be started again
    })

    it('a record that says running for a mission that is no longer the active one shows as not running', async () => {
      navMock.status.mockResolvedValue(navRunning('running', 'some-other-mission'))
      await mountView([job({ status: 'running', mission_id: 'm' })])
      expect(wrapper!.findComponent(JobsCard).text()).toContain('Not running')
    })

    it('a job the E-stop parked shows as paused, although its record still says running', async () => {
      navMock.status.mockResolvedValue(navRunning('paused'))
      await mountView([job({ status: 'running', mission_id: 'm' })], {
        emergency_stop_active: true,
      })
      const card = wrapper!.findComponent(JobsCard)
      expect(card.text()).toContain('Paused')
      expect(card.get('[data-testid="job-j1-paused"]').text()).toContain('Paused by E-stop')
    })

    it('says when the run state could not be read, and shows the stored status', async () => {
      navMock.status.mockRejectedValue(new Error('Network Error'))
      await mountView([job({ status: 'running', mission_id: 'm' })])
      expect(wrapper!.get('[data-testid="jobs-state-note"]').text()).toContain(
        'Job statuses shown are the stored ones'
      )
    })

    it('pause: says nothing was paused when the backend answers "idle"', async () => {
      navMock.status.mockResolvedValue(navRunning())
      await mountView([job({ status: 'running', mission_id: 'm' })])
      apiMock.post.mockResolvedValue({
        data: { job: job(), autonomy: { status: 'idle', mode: 'idle', mission_id: null } },
      })
      await wrapper!
        .findAll('button')
        .find((b) => b.text() === 'Pause')!
        .trigger('click')
      await flushPromises()
      expect(useToastStore().toasts.some((t) => t.message.startsWith('Nothing was paused'))).toBe(
        true
      )
    })

    it('resume: says nothing was resumed when the backend answers "idle", never "resumed"', async () => {
      navMock.status.mockResolvedValue(navRunning('paused'))
      await mountView([job({ status: 'paused', mission_id: 'm' })])
      const confirm = useConfirmStore()
      apiMock.post.mockResolvedValue({
        data: { job: job(), autonomy: { status: 'idle', mode: 'idle', mission_id: null } },
      })
      await wrapper!
        .findAll('button')
        .find((b) => b.text().startsWith('Resume'))!
        .trigger('click')
      await flushPromises()
      confirm.confirm()
      await flushPromises()
      const messages = useToastStore().toasts.map((t) => t.message)
      expect(messages.some((m) => m.startsWith('Nothing to resume'))).toBe(true)
      expect(messages.some((m) => m === 'Job resumed')).toBe(false)
    })
  })

  describe('a job that stands still', () => {
    const hold = {
      run: 'mission',
      cause: 'obstacle',
      detail: 'Obstacle 0.30 m ahead, so the mower waits.',
      distance_m: 0.3,
      sensors: [],
      since: '2026-12-24T10:31:00Z',
    }
    beforeEach(() => vi.useFakeTimers())
    afterEach(() => vi.useRealTimers())

    it('says why under the running job, and drops it when the mower goes on', async () => {
      navMock.status.mockResolvedValue({ ...navRunning(), obstacle_hold: hold })
      const view = await mountView([job({ status: 'running', mission_id: 'm' })])
      const card = view.findComponent(JobsCard)
      const note = card.get('[data-testid="job-j1-hold"]').text()
      expect(note).toContain('Standing still, not finished')
      expect(note).toContain('Obstacle 0.30 m ahead')
      expect(card.text()).toContain('Running')

      navMock.status.mockResolvedValue({ ...navRunning(), obstacle_hold: null })
      await vi.advanceTimersByTimeAsync(3000)
      expect(card.find('[data-testid="job-j1-hold"]').exists()).toBe(false)
    })

    it("does not put another run's hold under a job", async () => {
      navMock.status.mockResolvedValue({
        ...navRunning(),
        obstacle_hold: { ...hold, run: 'return_home' },
      })
      const view = await mountView([job({ status: 'running', mission_id: 'm' })])
      expect(view.find('[data-testid="job-j1-hold"]').exists()).toBe(false)
    })
  })

  describe('stopping and deleting', () => {
    it('stops a running job through the cancel route, never by deleting its record', async () => {
      navMock.status.mockResolvedValue(navRunning())
      await mountView([job({ status: 'running', mission_id: 'm' })])
      const confirm = useConfirmStore()
      await wrapper!
        .findAll('button')
        .find((b) => b.text() === 'Stop job')!
        .trigger('click')
      await flushPromises()
      confirm.confirm()
      await flushPromises()
      expect(apiMock.post).toHaveBeenCalledWith('/api/v2/planning/jobs/j1/cancel')
      expect(apiMock.delete).not.toHaveBeenCalled()
    })

    it('deletes the record of a job that is not running', async () => {
      await mountView([job()])
      const confirm = useConfirmStore()
      await wrapper!
        .findAll('button')
        .find((b) => b.text() === 'Delete')!
        .trigger('click')
      await flushPromises()
      confirm.confirm()
      await flushPromises()
      expect(apiMock.delete).toHaveBeenCalledWith('/api/v2/planning/jobs/j1')
    })
  })

  describe('a due reminder', () => {
    const posted = () => apiMock.post.mock.calls.map((c) => c[0])
    const accept = (missionId = 'm') =>
      apiMock.post.mockImplementation(async (url: string, body?: unknown) => {
        if (url === '/api/v2/planning/jobs')
          return { data: job({ id: 'j9', name: (body as { name: string }).name }) }
        if (url.endsWith('/start'))
          return {
            data: {
              job: job({ status: 'running' }),
              autonomy: { status: 'started', mission_id: missionId },
            },
          }
        if (url.endsWith('/started')) return { data: reminder({ status: 'started' }) }
        return { data: {} }
      })
    beforeEach(() => {
      backend.due = [reminder()]
      routeQuery.current = {}
    })
    afterEach(() => {
      backend.due = []
      routeQuery.current = {}
    })

    it('is listed at the top of Current Jobs with its job, and nothing is sent until Start is pressed', async () => {
      await mountView([job()])
      const item = wrapper!.get('[data-testid="due-item-d1"]').text()
      expect(item).toContain('Front weekly')
      expect(item).toContain('Planning job "Front lawn"')
      expect(item).toContain('Mon 23 Nov, 07:30 UTC')
      expect(wrapper!.get('[data-testid="due-card"]').text()).toContain(
        'Schedules remind; they never start the mower.'
      )
      expect(apiMock.post).not.toHaveBeenCalled()
    })

    it('Start runs the job through the normal start route, then records it on the reminder', async () => {
      navMock.status.mockResolvedValue(navRunning())
      accept('m')
      await mountView([job()])
      await wrapper!.get('[data-testid="due-start-d1"]').trigger('click')
      await flushPromises()
      expect(posted()).toEqual([
        '/api/v2/planning/jobs/j1/start',
        '/api/v2/schedules/due/d1/started',
      ])
      expect(apiMock.post).toHaveBeenLastCalledWith('/api/v2/schedules/due/d1/started', {
        planning_job_id: 'j1',
        mission_id: 'm',
      })
      expect(wrapper!.find('[data-testid="due-item-d1"]').exists()).toBe(false) // started: no longer open
    })

    it('a refused start shows the backend reason and the reminder is not marked started', async () => {
      apiMock.post.mockResolvedValue({
        data: {
          job: job({ status: 'running' }),
          autonomy: {
            status: 'rejected',
            mode: 'idle',
            mission_id: null,
            detail:
              'Cannot start: the tractor is not authorised (authorise it on the Tractor page first).',
          },
        },
      })
      await mountView([job()])
      await wrapper!.get('[data-testid="due-start-d1"]').trigger('click')
      await flushPromises()
      expect(posted()).toEqual(['/api/v2/planning/jobs/j1/start'])
      expect(
        useToastStore().toasts.some(
          (t) =>
            t.message ===
            'Job not started: Cannot start: the tractor is not authorised (authorise it on the Tractor page first).'
        )
      ).toBe(true)
      expect(wrapper!.find('[data-testid="due-item-d1"]').exists()).toBe(true)
    })

    it('while the engine is not running, Start is disabled with the reason beside it and nothing is sent', async () => {
      await mountView([job()], { engine: 'off', engine_running: false })
      const start = wrapper!.get('[data-testid="due-start-d1"]')
      expect((start.element as HTMLButtonElement).disabled).toBe(true)
      expect(wrapper!.get('[data-testid="due-start-why-d1"]').text()).toBe(
        'Cannot start: the engine is not running (start it with the key first).'
      )
      expect(start.attributes('aria-describedby')).toBe('due-why-d1')
      expect(apiMock.post).not.toHaveBeenCalled()
    })

    it('a reminder for zones creates the planning job the way Mow does, starts it, then records it', async () => {
      backend.due = [reminder({ job: { planning_job_id: null, zones: ['z1'], pattern: null } })]
      navMock.status.mockResolvedValue(navRunning())
      accept('m2')
      await mountView([])
      await wrapper!.get('[data-testid="due-start-d1"]').trigger('click')
      await flushPromises()
      expect(apiMock.post.mock.calls).toEqual([
        ['/api/v2/planning/jobs', { name: 'Front weekly', zones: ['z1'] }],
        ['/api/v2/planning/jobs/j9/start'],
        ['/api/v2/schedules/due/d1/started', { planning_job_id: 'j9', mission_id: 'm2' }],
      ])
    })

    it('?due= opens Current Jobs on that reminder and starts nothing', async () => {
      routeQuery.current = { due: 'd1' }
      await mountView([job()])
      await flushPromises()
      expect(wrapper!.get('[data-testid="due-item-d1"]').classes()).toContain('focused')
      expect(apiMock.post).not.toHaveBeenCalled()
    })

    it('offers no Start for a job the mower is already running or holding paused: its own controls apply', async () => {
      navMock.status.mockResolvedValue(navRunning('paused'))
      await mountView([job({ status: 'running', mission_id: 'm' })])
      const start = wrapper!.get('[data-testid="due-start-d1"]')
      expect((start.element as HTMLButtonElement).disabled).toBe(true)
      expect(wrapper!.get('[data-testid="due-item-d1"]').text()).toContain(
        'This job is paused. Resume it from the list below, which asks first.'
      )
      expect(start.attributes('aria-describedby')).toBe('due-missing-d1')
      expect(apiMock.post).not.toHaveBeenCalled()
    })
  })
})
