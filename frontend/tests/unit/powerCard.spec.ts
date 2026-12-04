import { describe, it, beforeEach, expect, vi } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'

vi.mock('@/services/api', () => ({
  systemApi: {
    getStatus: vi.fn().mockResolvedValue({ status: 'Active', uptime: '1h 0m' }),
  },
  settingsApi: {
    getSettings: vi.fn().mockResolvedValue({ system: { unit_system: 'metric' } }),
  },
  controlApi: {
    emergencyStop: vi.fn().mockResolvedValue(undefined),
  },
  telemetryApi: {
    getCurrent: vi.fn(),
  },
  weatherApi: {
    getCurrent: vi.fn().mockResolvedValue({}),
  },
  maintenanceApi: {
    getImuCalibrationStatus: vi.fn().mockResolvedValue({ in_progress: false, last_result: null }),
    runImuCalibration: vi.fn().mockResolvedValue({
      calibration_score: 3,
      calibration_status: 'calibrated',
      status: 'completed',
      timestamp: new Date().toISOString(),
      steps: [],
    }),
  },
}))

vi.mock('@/services/websocket', () => ({
  useWebSocket: () => {
    return {
      connected: { value: false },
      connecting: { value: false },
      connect: vi.fn(async () => {
        /* no-op */
      }),
      subscribe: vi.fn(),
      unsubscribe: vi.fn(),
      setCadence: vi.fn(),
      dispatchTestMessage: vi.fn(),
    }
  },
}))

import DashboardView from '@/views/DashboardView.vue'
import { telemetryApi } from '@/services/api'

const makePowerTelemetry = () => ({
  battery: { percentage: 77.1, voltage: 12.6 },
  power: {
    battery_voltage: 12.6,
    battery_current: 1.6,
    battery_power: 20.2,
  },
})

const mountDashboard = async () => {
  const pinia = createPinia()
  setActivePinia(pinia)
  vi.mocked(telemetryApi.getCurrent).mockResolvedValue({
    ...makePowerTelemetry(),
    position: {},
    tof: { left: {}, right: {} },
    imu: {},
  } as any)

  const wrapper = mount(DashboardView, { global: { plugins: [pinia] } })
  await flushPromises()
  return wrapper
}

describe('Power card metrics', () => {
  beforeEach(() => vi.clearAllMocks())

  it('renders battery metrics with correct normalization', async () => {
    const wrapper = await mountDashboard()

    // Battery
    expect(wrapper.vm.batteryVoltageDisplay).toBe('12.6')
    expect(wrapper.vm.batteryChargeStateDisplay).toBe('CHARGING')

    wrapper.unmount()
  })
})
