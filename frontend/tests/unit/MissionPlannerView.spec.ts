import { flushPromises, mount } from '@vue/test-utils';
import { createPinia, setActivePinia } from 'pinia';
import MissionPlannerView from '@/views/MissionPlannerView.vue';
import { useMissionStore } from '@/stores/mission';
import { useMapStore } from '@/stores/map';
import { useConfirmStore } from '@/stores/confirm';
import { useTractorStore } from '@/stores/tractor';
import { makeTractorState } from './helpers/tractorFixtures';
import apiService from '@/services/api';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const mapPaneStub = { _leaflet_pos: { x: 0, y: 0 } }

const layerGroupInstance = {
  addTo: vi.fn(() => layerGroupInstance),
  clearLayers: vi.fn(),
  removeLayer: vi.fn(),
}

const tileLayerInstance = {
  addTo: vi.fn(() => tileLayerInstance),
}

const markerInstance = {
  addTo: vi.fn(() => markerInstance),
  on: vi.fn(),
  setLatLng: vi.fn(),
}

const polylineInstance = {
  addTo: vi.fn(() => polylineInstance),
}

const circleInstance = {
  addTo: vi.fn(() => circleInstance),
}

const circleMarkerInstance = {
  addTo: vi.fn(() => circleMarkerInstance),
}

const mapInstance = {
  setView: vi.fn(),
  on: vi.fn((event: string, handler: () => void) => {
    if (event === 'load') {
      handler()
    }
  }),
  off: vi.fn(),
  remove: vi.fn(),
  eachLayer: vi.fn(),
  whenReady: vi.fn((handler: () => void) => handler()),
  getZoom: vi.fn(() => 18),
  _mapPane: mapPaneStub,
}

// Mock Leaflet with required stubs
vi.mock('leaflet', () => ({
  default: {
    map: vi.fn(() => mapInstance),
    layerGroup: vi.fn(() => layerGroupInstance),
    tileLayer: vi.fn(() => tileLayerInstance),
    marker: vi.fn(() => markerInstance),
    polyline: vi.fn(() => polylineInstance),
    circle: vi.fn(() => circleInstance),
    circleMarker: vi.fn(() => circleMarkerInstance),
    divIcon: vi.fn(() => ({})),
    Icon: {
      Default: {
        mergeOptions: vi.fn(),
      },
    },
  },
}));

vi.mock('@/components/MissionWaypointList.vue', () => ({
  default: {
    name: 'MissionWaypointList',
    template: '<div class="mission-waypoint-list" />',
  },
}))

// The map is Leaflet's business; these tests read what the view hands it.
vi.mock('@/components/mission/MissionMap.vue', () => ({
  default: {
    name: 'MissionMap',
    props: ['waypoints', 'mowerPosition', 'followMower', 'plannedPath'],
    template: '<div class="mission-map-stub" />',
  },
}))

// The telemetry socket: tests push position blocks through the handlers the view subscribes.
const socketHandlers = new Map<string, (payload: unknown) => void>()
vi.mock('@/services/websocket', () => ({
  useWebSocket: () => ({
    connect: vi.fn(async () => undefined),
    disconnect: vi.fn(),
    subscribe: vi.fn((topic: string, handler: (payload: unknown) => void) => {
      socketHandlers.set(topic, handler)
    }),
    unsubscribe: vi.fn(),
  }),
}))

const mockedApi = apiService as unknown as {
  get: ReturnType<typeof vi.fn>
  post: ReturnType<typeof vi.fn>
}

function primeMapStore() {
  const mapStore = useMapStore()
  mapStore.configuration = {
    config_id: 'default',
    config_version: 1,
    provider: 'osm',
    provider_metadata: {},
    boundary_zone: null,
    exclusion_zones: [],
    mowing_zones: [],
    markers: [],
    center_point: null,
    zoom_level: 18,
    map_rotation_deg: 0,
    validation_errors: [],
    last_modified: '2025-10-25T15:28:33.451Z',
    created_at: '2025-10-25T15:28:33.451Z',
  } as any
  mapStore.loadConfiguration = vi.fn().mockResolvedValue(undefined)
}

describe('MissionPlannerView.vue', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    primeMapStore()

    mockedApi.get.mockImplementation((url: string) => {
      if (url.startsWith('/api/v2/settings/maps')) {
        return Promise.resolve({ data: { provider: 'osm', style: 'standard', api_key: '' } })
      }
      if (url.startsWith('/api/v2/map/configuration')) {
        return Promise.resolve({ data: { provider: 'osm', zones: [], markers: [], updated_at: '2025-10-25T15:28:33.451Z' } })
      }
      return Promise.resolve({ data: {} })
    })

    mockedApi.post.mockResolvedValue({ data: {} })
  })

  it('renders the mission planner view', async () => {
    const wrapper = mount(MissionPlannerView)
    await flushPromises()
    expect(wrapper.find('h1').text()).toBe('Mission Planner')
  })

  it('allows creating a mission', async () => {
    const wrapper = mount(MissionPlannerView)
    const missionStore = useMissionStore()
    missionStore.addWaypoint(51.5, -0.09)
    const createMissionSpy = vi.spyOn(missionStore, 'createMission').mockResolvedValue(undefined as any)

    await flushPromises()
    const nameInput = wrapper.find('input[placeholder="Mission Name"]')
    await nameInput.setValue('Test Mission')
    const createButton = wrapper.findAll('button').find(btn => btn.text() === 'Create Mission')!
    await createButton.trigger('click')

    expect(createMissionSpy).toHaveBeenCalledWith('Test Mission')
  })

  describe('GPS accuracy', () => {
    async function showPosition(accuracy: unknown) {
      const wrapper = mount(MissionPlannerView)
      await flushPromises()
      const position: Record<string, unknown> = { latitude: 40.0, longitude: -75.0 }
      if (accuracy !== undefined) position.accuracy = accuracy
      socketHandlers.get('telemetry.navigation')!({ position })
      await flushPromises()
      return wrapper
    }

    it.each([null, undefined, '', 'n/a'])('shows %s as unknown, never 0 m', async (accuracy) => {
      const wrapper = await showPosition(accuracy)
      const text = wrapper.get('[data-testid="gps-accuracy"]').text()
      expect(text).toContain('unknown')
      expect(text).not.toContain('0 m')
    })

    it('shows a reported accuracy in metres, a real 0 included', async () => {
      expect((await showPosition(0.03)).get('[data-testid="gps-accuracy"]').text()).toContain('0.03 m')
      expect((await showPosition(0)).get('[data-testid="gps-accuracy"]').text()).toContain('0.00 m')
    })
  })

  describe('with a mission on the mower', () => {
    const waypoints = [{ id: 'a', lat: 1, lon: 1, blade_on: false, speed: 50 }]
    async function mountWithMission(opts: { status: string; tractor?: Parameters<typeof makeTractorState>[0]; hold?: () => unknown }) {
      mockedApi.get.mockImplementation((url: string) => {
        if (url === '/api/v2/missions/list') {
          return Promise.resolve({ data: [{ id: 'm1', name: 'Front lawn', waypoints, created_at: 'x' }] })
        }
        if (url === '/api/v2/missions/m1/status') {
          return Promise.resolve({ data: { mission_id: 'm1', status: opts.status, completion_percentage: 40, current_waypoint_index: 0, obstacle_hold: opts.hold?.() ?? null } })
        }
        return Promise.resolve({ data: { provider: 'osm' } })
      })
      vi.spyOn(useTractorStore(), 'fetchState').mockResolvedValue(undefined as any)
      useTractorStore().state = makeTractorState({ authorized: true, engine: 'running', engine_running: true, ...opts.tractor })
      const wrapper = mount(MissionPlannerView)
      await flushPromises()
      return wrapper
    }
    const btn = (w: ReturnType<typeof mount>, id: string) => w.get(`[data-testid="${id}"]`)

    it('adopts the paused mission after a reload and shows real status', async () => {
      const wrapper = await mountWithMission({ status: 'paused' })
      expect(btn(wrapper, 'mission-status-badge').text()).toBe('Paused')
      expect(btn(wrapper, 'mission-progress').text()).toContain('40%')
      expect(wrapper.get('[data-testid="mission-list"]').text()).toContain('Front lawn')
    })

    it('says "Paused by E-stop" and that clearing does not restart it', async () => {
      const wrapper = await mountWithMission({ status: 'paused', tractor: { emergency_stop_active: true, authorized: false } })
      const note = btn(wrapper, 'paused-by-estop').text()
      expect(note).toContain('Paused by E-stop')
      expect(note).toContain('drives back to the waypoint it stopped at')
      expect(note).toContain('does not record the cause')
    })

    it('blocks Resume while the E-stop is latched and says why', async () => {
      const wrapper = await mountWithMission({ status: 'paused', tractor: { emergency_stop_active: true } })
      expect((btn(wrapper, 'mission-resume').element as HTMLButtonElement).disabled).toBe(true)
      expect(btn(wrapper, 'resume-why').text()).toContain('Emergency stop active')
    })

    it('Resume asks first, naming the waypoint it stopped at, and posts only after the operator agrees', async () => {
      const wrapper = await mountWithMission({ status: 'paused' })
      const confirm = useConfirmStore()
      mockedApi.post.mockClear()

      await btn(wrapper, 'mission-resume').trigger('click')
      await flushPromises()
      expect(confirm.pending?.title).toBe('Resume from where it stopped?')
      expect(confirm.pending?.message).toContain('drive in a straight line back to waypoint 1, with the blade off')
      expect(confirm.pending?.confirmLabel).toBe('Resume')
      expect(mockedApi.post).not.toHaveBeenCalled()

      confirm.confirm()
      await flushPromises()
      expect(mockedApi.post).toHaveBeenCalledWith('/api/v2/missions/m1/resume', {})
    })

    it('does not resume when the operator declines', async () => {
      const wrapper = await mountWithMission({ status: 'paused' })
      const confirm = useConfirmStore()
      mockedApi.post.mockClear()
      await btn(wrapper, 'mission-resume').trigger('click')
      await flushPromises()
      confirm.cancel()
      await flushPromises()
      expect(mockedApi.post).not.toHaveBeenCalled()
    })

    it('refuses Start while the engine is not running and shows the backend\'s words', async () => {
      const wrapper = await mountWithMission({
        status: 'idle',
        tractor: { engine: 'off', engine_running: false },
      })
      await wrapper.get('.mission-item').trigger('click') // an idle mission is selected by tapping it
      expect((btn(wrapper, 'mission-start').element as HTMLButtonElement).disabled).toBe(true)
      expect(btn(wrapper, 'start-why').text()).toBe(
        'Cannot start: the engine is not running (start it with the key first).'
      )
    })

    it('enables Start when the engine is marked running and nothing else is in the way', async () => {
      const wrapper = await mountWithMission({ status: 'idle' })
      await wrapper.get('.mission-item').trigger('click')
      expect((btn(wrapper, 'mission-start').element as HTMLButtonElement).disabled).toBe(false)
    })

    const HOLD = {
      run: 'mission',
      cause: 'sensor',
      detail: 'The left distance sensor does not read, so the mower stands.',
      distance_m: null,
      sensors: ['tof_left'],
      since: '2026-12-24T10:31:00Z',
    }

    it('says why a running mission stands and since when, and drops it when the mower goes on', async () => {
      vi.useFakeTimers()
      try {
        let hold: unknown = HOLD
        const wrapper = await mountWithMission({ status: 'running', hold: () => hold })
        const note = btn(wrapper, 'mission-hold').text()
        expect(note).toContain('Standing still, not finished')
        expect(note).toContain('The left distance sensor does not read')
        expect(note).toContain(`Since ${new Date(HOLD.since).toLocaleTimeString()}`)
        expect(btn(wrapper, 'mission-status-badge').text()).toBe('Running')

        hold = null
        await vi.advanceTimersByTimeAsync(2000)
        expect(wrapper.find('[data-testid="mission-hold"]').exists()).toBe(false)
        wrapper.unmount()
      } finally {
        vi.useRealTimers()
      }
    })

    it('reads the chosen mission again when the page is opened again, so no old hold stays up', async () => {
      vi.useFakeTimers()
      try {
        let hold: unknown = HOLD
        const first = await mountWithMission({ status: 'running', hold: () => hold })
        first.unmount()
        const again = mount(MissionPlannerView)
        await flushPromises()
        expect(again.find('[data-testid="mission-hold"]').exists()).toBe(true)
        hold = null
        await vi.advanceTimersByTimeAsync(2000)
        expect(again.find('[data-testid="mission-hold"]').exists()).toBe(false)
        again.unmount()
      } finally {
        vi.useRealTimers()
      }
    })
  })
})
