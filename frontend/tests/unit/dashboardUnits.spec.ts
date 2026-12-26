import { describe, it, beforeEach, expect, vi } from 'vitest'
import { ref, nextTick } from 'vue'
import { mount, flushPromises } from '@vue/test-utils'
import { setActivePinia, createPinia, storeToRefs } from 'pinia'

// The telemetry socket: a test sends a message through the handler the view subscribed.
const { topics } = vi.hoisted(() => ({ topics: new Map<string, (data: unknown) => void>() }))

// Mock API modules first, before importing components
vi.mock('@/services/api', () => ({
  systemApi: {
    getStatus: vi.fn(),
  },
  controlApi: {
    emergencyStop: vi.fn().mockResolvedValue(undefined),
  },
  telemetryApi: {
    getCurrent: vi.fn(),
  },
  weatherApi: {
    getCurrent: vi.fn(),
  },
  settingsApi: {
    getSettings: vi.fn(),
  },
  maintenanceApi: {
    getImuCalibrationStatus: vi.fn(),
    runImuCalibration: vi.fn(),
  },
}))

vi.mock('@/services/websocket', () => ({
  useWebSocket: () => {
    const connected = ref(false)
    const connecting = ref(false)
    return {
      connected,
      connecting,
      connect: vi.fn(async () => {
        connected.value = true
      }),
      subscribe: vi.fn((topic: string, handler: (data: unknown) => void) => {
        topics.set(topic, handler)
      }),
      unsubscribe: vi.fn(),
      setCadence: vi.fn(),
    }
  },
}))

// Import after mocking
import DashboardView from '@/views/DashboardView.vue'
import { usePreferencesStore } from '@/stores/preferences'
import { systemApi, telemetryApi, weatherApi, settingsApi, maintenanceApi } from '@/services/api'

// Create telemetry factory function
const createTelemetryPayload = () => ({
  battery: { percentage: 55.5, voltage: 12.4 },
  position: {
    latitude: 37.123456,
    longitude: -122.123456,
    accuracy: 1.2,
    hdop: 0.8,
    satellites: 12,
    speed: 1.5,
    rtk_status: 'fix',
  },
  environmental: {
    temperature_c: 22,
    humidity_percent: 45,
    pressure_hpa: 1012,
    altitude_m: 10,
  },
  tof: {
    left: { distance_mm: 1200, range_status: 'valid', signal_strength: 200 },
    right: { distance_mm: 1300, range_status: 'valid', signal_strength: 210 },
  },
  imu: {
    calibration: 2,
    calibration_status: 'calibrated',
  },
  motor_status: 'idle',
  source: 'hardware',
})

const defaultSystemStatus = { status: 'Active', uptime: '1h 0m' }

describe('DashboardView unit preferences', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    vi.mocked(systemApi.getStatus).mockResolvedValue(defaultSystemStatus)
    vi.mocked(telemetryApi.getCurrent).mockResolvedValue(createTelemetryPayload())
    vi.mocked(weatherApi.getCurrent).mockResolvedValue({})
    vi.mocked(maintenanceApi.getImuCalibrationStatus).mockResolvedValue({ in_progress: false, last_result: null })
    vi.mocked(maintenanceApi.runImuCalibration).mockResolvedValue({
      calibration_score: 3,
      calibration_status: 'calibrated',
      status: 'completed',
      timestamp: new Date().toISOString(),
      steps: [],
    })
  })

  it('updates unit-dependent computed values when preference changes', async () => {
    vi.mocked(settingsApi.getSettings).mockResolvedValue({ system: { unit_system: 'metric' } })
    const pinia = createPinia()
    setActivePinia(pinia)

    const wrapper = mount(DashboardView, {
      global: {
        plugins: [pinia],
      },
    })

    await flushPromises()

    const preferences = usePreferencesStore()

    expect(wrapper.vm.speedUnit).toBe('m/s')
    expect(wrapper.vm.temperatureUnit).toBe('°C')
    expect(wrapper.vm.altitudeUnit).toBe('m')
    expect(wrapper.vm.pressureUnit).toBe('hPa')
    expect(wrapper.vm.tofUnit).toBe('cm')
    expect(wrapper.vm.speedDisplay).toBe('1.5')
    expect(wrapper.vm.temperatureDisplay).toBe('22.0')
    expect(wrapper.vm.altitudeDisplay).toBe('10.0')
    expect(wrapper.vm.pressureDisplay).toBe('1012.0')
    expect(wrapper.vm.tofLeftDisplay).toBe('120.0')

    preferences.setUnitSystem('imperial')
    await nextTick()
    await nextTick()

    expect(wrapper.vm.speedUnit).toBe('mph')
    expect(wrapper.vm.temperatureUnit).toBe('°F')
    expect(wrapper.vm.altitudeUnit).toBe('ft')
    expect(wrapper.vm.pressureUnit).toBe('inHg')
    expect(wrapper.vm.tofUnit).toBe('in')
    expect(wrapper.vm.speedDisplay).toBe('3.4')
    expect(wrapper.vm.temperatureDisplay).toBe('71.6')
    expect(wrapper.vm.altitudeDisplay).toBe('32.8')
    expect(wrapper.vm.pressureDisplay).toBe('29.88')
    expect(wrapper.vm.tofLeftDisplay).toBe('47.2')

    wrapper.unmount()
  })

  it('says beside the mode why a run stands, and drops it when the mower goes on', async () => {
    vi.mocked(settingsApi.getSettings).mockResolvedValue({ system: { unit_system: 'metric' } })
    const pinia = createPinia()
    setActivePinia(pinia)
    const wrapper = mount(DashboardView, { global: { plugins: [pinia] } })
    await flushPromises()
    const progress = { current_job: 'Front lawn', status: 'running', progress_percent: 10 }
    const hold = {
      run: 'return_home',
      cause: 'sensor',
      detail: 'The left distance sensor does not read, so the mower stands.',
      distance_m: null,
      sensors: ['tof_left'],
      since: '2026-12-24T10:31:00Z',
    }

    const send = topics.get('jobs.progress') as (data: unknown) => void
    send({ ...progress, obstacle_hold: hold })
    await nextTick()
    const row = wrapper.get('[data-testid="dashboard-hold"]').text()
    expect(row).toContain('Standing still, not finished')
    expect(row).toContain('Return to Home')
    expect(row).toContain('The left distance sensor does not read')

    send({ ...progress, obstacle_hold: null })
    await nextTick()
    expect(wrapper.find('[data-testid="dashboard-hold"]').exists()).toBe(false)

    // A plan from the GPU machine is named as this property names that machine.
    send({ ...progress, obstacle_hold: { ...hold, run: 'thor_plan', gpu_host_name: 'V100 server' } })
    await nextTick()
    expect(wrapper.get('[data-testid="dashboard-hold"]').text()).toContain("The V100 server's plan")
    send({ ...progress, obstacle_hold: null })
    await nextTick()

    // A return or an AI run is no job: jobs.progress says idle. A held one does not read IDLE.
    send({ current_job: '', status: 'idle', progress_percent: 0, obstacle_hold: hold })
    await nextTick()
    expect(wrapper.get('[data-testid="dashboard-mode"]').text()).not.toContain('IDLE')
    expect(wrapper.get('[data-testid="dashboard-mode"]').text()).toContain('RUNNING')
    wrapper.unmount()
  })

  it('applies imperial preference from settings API on load', async () => {
    vi.mocked(settingsApi.getSettings).mockResolvedValue({ system: { unit_system: 'imperial' } })
    const pinia = createPinia()
    setActivePinia(pinia)

    const wrapper = mount(DashboardView, {
      global: {
        plugins: [pinia],
      },
    })

    await flushPromises()

  const preferences = usePreferencesStore()
  const { unitSystem } = storeToRefs(preferences)
  expect(unitSystem.value).toBe('imperial')
    expect(wrapper.vm.speedUnit).toBe('mph')
    expect(wrapper.vm.temperatureUnit).toBe('°F')
    expect(wrapper.vm.altitudeUnit).toBe('ft')
    expect(wrapper.vm.pressureUnit).toBe('inHg')
    expect(wrapper.vm.tofUnit).toBe('in')

    wrapper.unmount()
  })
})
