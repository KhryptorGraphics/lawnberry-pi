// Planning shows what the backend returns, or says plainly that it has nothing:
// no seeded jobs, no invented history, no pattern percentages. Start, resume
// and stop go through the lifecycle routes, and a refusal is shown, not hidden.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount, flushPromises, type VueWrapper } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'
import { makeTractorState } from './helpers/tractorFixtures'

const { apiMock, routerPush, mapConfig, navMock } = vi.hoisted(() => ({
  apiMock: {
    get: vi.fn(),
    post: vi.fn(),
    put: vi.fn(),
    delete: vi.fn(),
  },
  routerPush: vi.fn(),
  mapConfig: { current: null as Record<string, unknown> | null },
  navMock: { status: vi.fn(), startAutonomous: vi.fn() },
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

const NAV_IDLE = { mode: 'idle', active: false, mission_id: null, mission_status: null, completion_percentage: 0 }
const navRunning = (status = 'running', id = 'm') => ({ mode: 'autonomous', active: true, mission_id: id, mission_status: status, completion_percentage: 0 })

const job = (over: Record<string, unknown> = {}) => ({
  id: 'j1',
  name: 'Front lawn',
  zones: ['z1'],
  priority: 1,
  enabled: true,
  created_at: '2026-11-22T00:00:00Z',
  ...over,
})

async function mountView(
  jobs: unknown[] = [],
  tractor: Parameters<typeof makeTractorState>[0] = {}
) {
  apiMock.get.mockImplementation(async (url: string) => {
    if (url === '/api/v2/planning/jobs') return { data: jobs }
    if (url === '/api/v2/weather/current')
      return { data: { temperature_c: 21.5, humidity_percent: 60, pressure_hpa: 1010 } }
    if (url === '/api/v2/weather/planning-advice')
      return { data: { advice: 'proceed', reasons: [] } }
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
      await mountView([job(), job({ id: 'j2', name: 'Back lawn', status: 'paused', mission_id: 'm' })])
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

    it('has no job history: it says the backend keeps none', async () => {
      await mountView([])
      expect(wrapper!.get('[data-testid="history-unavailable"]').text()).toContain(
        'does not record finished jobs'
      )
      expect(wrapper!.text()).not.toContain('Full Property Mow')
    })

    it('has no schedule list and no pattern percentages: both say they are not available', async () => {
      await mountView([])
      await clickTab('Scheduling')
      expect(
        wrapper!.findComponent(SchedulesCard).get('[data-testid="schedules-unavailable"]').text()
      ).toContain('no schedule endpoint')
      expect(wrapper!.text()).not.toContain('Weekly Full Property')

      await clickTab('Patterns')
      const patterns = wrapper!.findComponent(PatternsCard)
      expect(patterns.get('[data-testid="patterns-unavailable"]').text()).toContain('Not available')
      expect(patterns.text()).not.toMatch(/\d+%/)
    })

    it('shows the weather the backend reports, and "not measured" for ground conditions', async () => {
      await mountView([])
      await clickTab('Scheduling')
      expect(wrapper!.get('[data-testid="weather-value"]').text()).toBe('21.5°C, 60% humidity')
      expect(wrapper!.get('[data-testid="advice-value"]').text()).toBe('Proceed')
      expect(wrapper!.findComponent(SchedulesCard).text()).toContain('Not measured')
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
  })

  describe('starting', () => {
    it("refuses while the engine is not running, with the backend's words, and sends nothing", async () => {
      await mountView([job()], { engine: 'off', engine_running: false })
      const reason =
        'Cannot start mission: the engine is not running (crank it with the press-and-hold starter first)'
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
      expect(confirm.pending?.message).toContain('straight line back to the waypoint it stopped at, with the blade off')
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

  describe('a job\'s status is read from what the mower is doing, not from the job record', () => {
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
      await mountView([job({ status: 'running', mission_id: 'm' })], { emergency_stop_active: true })
      const card = wrapper!.findComponent(JobsCard)
      expect(card.text()).toContain('Paused')
      expect(card.get('[data-testid="job-j1-paused"]').text()).toContain('Paused by E-stop')
    })

    it('says when the run state could not be read, and shows the stored status', async () => {
      navMock.status.mockRejectedValue(new Error('Network Error'))
      await mountView([job({ status: 'running', mission_id: 'm' })])
      expect(wrapper!.get('[data-testid="jobs-state-note"]').text()).toContain('Job statuses shown are the stored ones')
    })

    it('pause: says nothing was paused when the backend answers "idle"', async () => {
      navMock.status.mockResolvedValue(navRunning())
      await mountView([job({ status: 'running', mission_id: 'm' })])
      apiMock.post.mockResolvedValue({ data: { job: job(), autonomy: { status: 'idle', mode: 'idle', mission_id: null } } })
      await wrapper!.findAll('button').find((b) => b.text() === 'Pause')!.trigger('click')
      await flushPromises()
      expect(useToastStore().toasts.some((t) => t.message.startsWith('Nothing was paused'))).toBe(true)
    })

    it('resume: says nothing was resumed when the backend answers "idle", never "resumed"', async () => {
      navMock.status.mockResolvedValue(navRunning('paused'))
      await mountView([job({ status: 'paused', mission_id: 'm' })])
      const confirm = useConfirmStore()
      apiMock.post.mockResolvedValue({ data: { job: job(), autonomy: { status: 'idle', mode: 'idle', mission_id: null } } })
      await wrapper!.findAll('button').find((b) => b.text().startsWith('Resume'))!.trigger('click')
      await flushPromises()
      confirm.confirm()
      await flushPromises()
      const messages = useToastStore().toasts.map((t) => t.message)
      expect(messages.some((m) => m.startsWith('Nothing to resume'))).toBe(true)
      expect(messages.some((m) => m === 'Job resumed')).toBe(false)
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
})
