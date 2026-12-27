/* eslint-disable @typescript-eslint/no-explicit-any -- fixtures are the contract document's JSON, patched loosely */
// Pages that used to show a default or swallow a failure, and now say what is missing:
// the battery card, the RTK panel, the AI page, the Telemetry cards, mission reasons.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import PowerCard, { type BatteryReading } from '@/components/dashboard/PowerCard.vue'
import EngineCard from '@/components/dashboard/EngineCard.vue'
import RtkDiagnosticsPanel from '@/components/RtkDiagnosticsPanel.vue'
import AIView from '@/views/AIView.vue'
import TelemetryView from '@/views/TelemetryView.vue'
import MetricWidget from '@/components/MetricWidget.vue'
import { useMissionStore } from '@/stores/mission'
import { useToastStore } from '@/stores/toast'
import { MISSION_REASONS, missionReasonWords } from '@/utils/missionText'
import apiClient, { getOpsInventory } from '@/services/api'

let wrapper: VueWrapper | null = null
afterEach(() => {
  wrapper?.unmount()
  wrapper = null
})
const err = (status: number | null, detail?: string) =>
  status === null ? new Error('Network Error') : { response: { status, data: detail ? { detail } : {}, headers: {} } }

describe('PowerCard: no reading is not zero', () => {
  const display = { batteryLevelDisplay: '77.1', batteryVoltageDisplay: '12.6', batteryCurrentDisplay: '1.60', batteryPowerDisplay: '20.2', batteryChargeStateDisplay: 'CHARGING' }
  const live: BatteryReading = { available: true, tone: 'ok', text: 'Live', detail: null, held: false }
  const mountCard = (reading: BatteryReading, props = display) => mount(PowerCard, { props: { reading, ...props } })

  it('a live reading labels the percentage as an estimate from voltage', () => {
    const w = mountCard(live)
    expect(w.get('[data-testid="battery-percentage"]').text()).toBe('77.1%')
    expect(w.get('[data-testid="battery-estimate"]').text()).toBe('Estimated from voltage')
    expect(w.get('[data-testid="battery-voltage"]').text()).toBe('12.6V')
    expect(w.find('[data-testid="battery-unavailable"]').exists()).toBe(false)
  })

  it('an unavailable reading shows the reason and none of 0.0% or 0.0V', () => {
    const w = mountCard(
      { available: false, tone: 'unknown', text: 'Unavailable', detail: 'The INA3221 is not online.', held: false },
      { ...display, batteryLevelDisplay: '--', batteryVoltageDisplay: '--' }
    )
    expect(w.get('[data-testid="battery-unavailable"]').text()).toContain('The INA3221 is not online.')
    expect(w.find('[data-testid="battery-percentage"]').exists()).toBe(false)
    expect(w.text()).not.toMatch(/0\.0\s*%|0\.0\s*V/)
  })

  it('a held reading is marked as held, with its age', () => {
    const w = mountCard({ available: true, tone: 'warn', text: 'Held', detail: 'Held last reading, 42 s old. It is not live.', held: true })
    expect(w.classes()).toContain('power-card--held')
    expect(w.get('[data-testid="battery-note"]').text()).toContain('42 s old')
  })
})

describe('EngineCard never says RUNNING as a fact', () => {
  const badge = (engine: 'off' | 'starting' | 'running', estop = false) =>
    mount(EngineCard, { props: { engine, emergencyStopActive: estop, moving: false } }).get('.badge').text()
  it('says assumed, and why', () => {
    expect(badge('running')).toBe('ASSUMED RUNNING')
    expect(badge('starting')).toBe('CRANKING')
    expect(badge('off')).toBe('OFF')
    expect(badge('running', true)).toBe('E-STOP')
    expect(mount(EngineCard, { props: { engine: 'running', emergencyStopActive: false, moving: false } }).get('[data-testid="engine-card-note"]').text()).toContain('No engine-run switch')
  })
})

describe('RtkDiagnosticsPanel', () => {
  beforeEach(() => vi.clearAllMocks())
  const body = (over: Record<string, unknown> = {}) => ({
    data: {
      ntrip: { enabled: true, connected: true, host: 'caster.example.net', port: 2101, mountpoint: 'MOUNT0', serial_device: '/dev/ttyAMA0', baudrate: 115200, gga_configured: true, gga_interval_s: 10, total_bytes_forwarded: 2048, approx_rate_bps: 900, last_forward_age_s: 0.8 },
      gps: { mode: 'rtk', reading: null, last_hdop: 0.9, rtk_status: 'RTK_FIXED', satellites: 14, nmea: null },
      hardware: { gps_type: 'LC29H-DA', gps_ntrip_enabled: true },
      ...over,
    },
  })
  const mountPanel = async () => {
    wrapper = mount(RtkDiagnosticsPanel)
    await flushPromises()
    return wrapper
  }
  const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()

  it('shows fix quality, connection state and the age of corrections as reported', async () => {
    apiClient.get.mockResolvedValue(body())
    await mountPanel()
    expect(text('ntrip-connected')).toBe('connected')
    expect(text('ntrip-age')).toBe('0.8 s ago')
    expect(wrapper!.text()).toContain('RTK_FIXED')
  })

  it('a failed read is a visible error with Retry, not silence', async () => {
    apiClient.get.mockRejectedValue(err(503, 'gps service down'))
    await mountPanel()
    expect(wrapper!.get('[data-testid="rtk-error"]').attributes('role')).toBe('alert')
    expect(text('rtk-error')).toContain('gps service down')
    expect(text('rtk-error')).toContain('Nothing is shown as fine')
    apiClient.get.mockResolvedValue(body())
    await wrapper!.get('[data-testid="rtk-retry"]').trigger('click')
    await flushPromises()
    expect(wrapper!.find('[data-testid="rtk-error"]').exists()).toBe(false)
  })

  it('an answer that is not RTK diagnostics is not shown as one', async () => {
    apiClient.get.mockResolvedValue({ data: {} })
    await mountPanel()
    expect(text('rtk-error')).toContain('not with RTK diagnostics')
  })

  it('NTRIP not running is said, not shown as "undefined:undefined" or "no"', async () => {
    apiClient.get.mockResolvedValue(body({ ntrip: { enabled: false }, gps: { rtk_status: 'NO_FIX' } }))
    await mountPanel()
    expect(text('ntrip-off')).toContain('not forwarding corrections')
    expect(wrapper!.text()).not.toContain('undefined')
  })

  it('a separate corrections service is named, not reported as "no corrections"', async () => {
    apiClient.get.mockResolvedValue(
      body({
        ntrip: { enabled: false, external_service: { unit: 'rtk-corrections.service', state: 'active' } },
        gps: { rtk_status: 'RTK_FIXED' },
      }),
    )
    await mountPanel()
    expect(text('ntrip-external')).toContain('rtk-corrections.service')
    expect(text('ntrip-external')).toContain('RTK_FIXED')
    expect(wrapper!.find('[data-testid="ntrip-off"]').exists()).toBe(false)
  })

  it('an RTK solution with no known source says corrections arrive from elsewhere', async () => {
    apiClient.get.mockResolvedValue(body({ ntrip: { enabled: false }, gps: { rtk_status: 'RTK_FLOAT' } }))
    await mountPanel()
    expect(text('ntrip-elsewhere')).toContain('RTK_FLOAT')
  })

  it('fields the backend did not send read "not reported", never 0 B or undefined', async () => {
    apiClient.get.mockResolvedValue(body({ ntrip: { enabled: true } }))
    await mountPanel()
    expect(text('ntrip-connected')).toBe('not reported')
    expect(wrapper!.text()).not.toContain('undefined')
    expect(wrapper!.text()).not.toMatch(/\b0 B\b/)
    expect(text('ntrip-age')).toBe('none forwarded')
  })
})

describe('AIView', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })
  const status = { enabled: true, mode: 'ai_autonomous', model_loaded: true, hailo_available: true, hailo_temperature: 52.3, using_hardware: true, safety_engaged: false, safety_reason: null, success_rate: 1, avg_latency_ms: 20, current_fps: 12.5, prediction_age_ms: 10, last_prediction: null }
  const metrics = { total_inferences: 10, safety_overrides: 0, avg_inference_time_ms: 20, inferences_per_second: 12.5, meets_target_fps: true, success_rate: 1, avg_confidence: 0.9, model_name: 'lawn', model_version: '1', hardware_accelerated: true }
  const route = (map: Record<string, unknown>) =>
    apiClient.get.mockImplementation(async (url: string) => {
      const v = map[url]
      if (v instanceof Error || (v && typeof v === 'object' && 'response' in (v as object))) throw v
      return { data: v ?? [] }
    })
  const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()

  it('as reported: model loaded and on the Hailo, inference running', async () => {
    route({ '/api/v2/ai/status': status, '/api/v2/ai/metrics': metrics, '/api/v2/ai/health': { healthy: true, message: 'ok' } })
    wrapper = mount(AIView)
    await flushPromises()
    expect(text('ai-status-badge')).toBe('ENABLED')
    expect(text('ai-model-loaded')).toBe('Yes')
    expect(text('ai-hailo')).toBe('Yes')
    expect(text('ai-inference')).toBe('Running, 12.5 per second')
  })

  it('no model: said, and the Hailo is not called absent', async () => {
    route({ '/api/v2/ai/status': { ...status, enabled: false, model_loaded: false, hailo_available: false, using_hardware: false, current_fps: 0 }, '/api/v2/ai/metrics': metrics, '/api/v2/ai/health': { healthy: true, message: 'ok' } })
    wrapper = mount(AIView)
    await flushPromises()
    expect(text('ai-hailo')).toBe('No')
    expect(wrapper.text()).not.toContain('Not present')
    expect(text('ai-inference')).toBe('Not running: AI is disabled')
  })

  it('says why the AI run stands, and drops it when the mower goes on', async () => {
    vi.useFakeTimers()
    try {
      const hold = { run: 'ai', cause: 'obstacle', detail: 'Obstacle 0.30 m ahead, so the mower waits.', distance_m: 0.3, sensors: [], since: '2026-12-24T10:31:00Z' }
      const map = { '/api/v2/ai/metrics': metrics, '/api/v2/ai/health': { healthy: true, message: 'ok' } }
      route({ ...map, '/api/v2/ai/status': { ...status, obstacle_hold: hold } })
      const view = mount(AIView)
      wrapper = view
      await flushPromises()
      expect(text('ai-hold')).toContain('Standing still, not finished')
      expect(text('ai-hold')).toContain('Obstacle 0.30 m ahead')
      expect(text('ai-safety')).toBe('obstacle stop holds')

      route({ ...map, '/api/v2/ai/status': { ...status, obstacle_hold: null } })
      await vi.advanceTimersByTimeAsync(3000)
      expect(view.find('[data-testid="ai-hold"]').exists()).toBe(false)
      expect(text('ai-safety')).toBe('clear')
    } finally {
      vi.useRealTimers()
    }
  })

  it('a refused start says why, never that AI is enabled', async () => {
    route({ '/api/v2/ai/status': { ...status, enabled: false, mode: 'manual' }, '/api/v2/ai/metrics': metrics, '/api/v2/ai/health': { healthy: true, message: 'ok' } })
    apiClient.post.mockResolvedValue({ data: { success: false, enabled: false, mode: 'manual', message: 'the left distance sensor does not read (check that it is fitted and wired)' } })
    const view = mount(AIView)
    wrapper = view
    await flushPromises()
    await view.findAll('button').find((b) => b.text() === 'Enable AI')?.trigger('click')
    await flushPromises()
    const toasts = useToastStore().toasts.map((t) => [t.type, t.message])
    expect(toasts).toEqual([['error', 'AI not enabled: the left distance sensor does not read (check that it is fitted and wired).']])
  })

  it('a failed status is UNAVAILABLE with Retry; no LOADING forever, no "clear" safety', async () => {
    route({ '/api/v2/ai/status': err(503, 'ai service down'), '/api/v2/ai/metrics': err(503), '/api/v2/ai/health': err(503) })
    wrapper = mount(AIView)
    await flushPromises()
    expect(text('ai-status-badge')).toBe('UNAVAILABLE')
    expect(text('ai-status-error')).toContain('ai service down')
    expect(wrapper!.find('[data-testid="ai-status-retry"]').exists()).toBe(true)
    expect(wrapper!.text()).not.toContain('LOADING')
    expect(wrapper!.text()).not.toContain('CPU / simulation')
    expect(wrapper!.text()).not.toMatch(/Safety\s*clear/)
  })

  it('offers the Pi HEFs the inventory reports, and keeps a free path as the fallback', async () => {
    route({
      '/api/v2/ai/status': status,
      '/api/v2/ai/metrics': metrics,
      '/api/v2/ai/health': { healthy: true, message: 'ok' },
    })
    vi.mocked(getOpsInventory).mockResolvedValue({
      models: [
        {
          host: 'pi5',
          state: 'deployed',
          model: 'yolo26s_yard1',
          classes: 26,
          path: '/data/hailo/models/yolo26s_yard1.hef',
        },
        { host: 'thor', state: 'offline', model: null, classes: null, path: null },
      ],
      calibration: {
        path: '',
        present: false,
        rms: null,
        baseline_m: null,
        created_at: null,
        mount: null,
        detail: null,
      },
      datasets: {
        recordings: 0,
        newest_recording_at: null,
        captures: 0,
        newest_capture_at: null,
        root: '',
      },
      backup: {
        path: '',
        newest_at: null,
        count: 0,
        timer: 'lawnberry-backup.timer',
        next_run: null,
        privileged: false,
      },
    })
    wrapper = mount(AIView)
    await flushPromises()

    const select = wrapper!.get('[data-testid="ai-model-choice"]')
    const options = select.findAll('option').map((option) => option.text())
    // The Pi's HEF and the free-text escape hatch; the Thor's TFLite is not deployable here.
    expect(options).toHaveLength(2)
    expect(options[0]).toContain('yolo26s_yard1')
    expect(options[0]).toContain('26 classes')
    expect(wrapper!.find('#model-path').exists()).toBe(false)

    await select.setValue('__other__')
    expect(wrapper!.find('#model-path').exists()).toBe(true)
  })

  it('without an inventory the path field is still there to deploy from', async () => {
    route({
      '/api/v2/ai/status': status,
      '/api/v2/ai/metrics': metrics,
      '/api/v2/ai/health': { healthy: true, message: 'ok' },
    })
    wrapper = mount(AIView)
    await flushPromises()
    expect(wrapper!.get('[data-testid="ai-model-choice"]').findAll('option')).toHaveLength(1)
    expect(wrapper!.find('#model-path').exists()).toBe(true)
  })
})

describe('Telemetry cards say how old each reading is', () => {
  it('MetricWidget: a held reading is dashed and says STALE with its age; an age is plain otherwise', () => {
    const held = mount(MetricWidget, { props: { label: 'Roll', value: '0.0', ageS: 44, stale: true } })
    expect(held.classes()).toContain('metric-widget--stale')
    expect(held.get('[data-testid="metric-age"]').text()).toBe('STALE · 44 s old')
    const live = mount(MetricWidget, { props: { label: 'HDOP', value: '0.90', ageS: 2.4 } })
    expect(live.get('[data-testid="metric-age"]').text()).toBe('2.4 s old')
    const none = mount(MetricWidget, { props: { label: 'Yaw', value: '—', note: 'No stream reported', stale: true } })
    expect(none.get('[data-testid="metric-age"]').text()).toBe('No stream reported')
  })

  it('TelemetryView: each card takes the age of its own reading, from the real response shapes', async () => {
    setActivePinia(createPinia())
    // GET /telemetry/stream: the health table. GET /dashboard/telemetry: the sensor values.
    // Both bodies are the SIM backend's own (2026-11-22), trimmed.
    ;(apiClient as any).getTelemetryStream = vi.fn().mockResolvedValue({
      data: {
        items: [
          { timestamp: '2026-11-22T13:01:36.910746+00:00', component_id: 'power', latency_ms: 0, status: 'healthy', metadata: {} },
          { timestamp: '2026-11-22T13:01:30.000000+00:00', component_id: 'power', latency_ms: 0, status: 'healthy', metadata: {} },
        ],
        latency_summary_ms: { avg: 0, min: 0, max: 0 },
        next_since: '2026-11-22T13:01:36.910746+00:00',
      },
    })
    const { telemetryApi } = (await import('@/services/api')) as any
    telemetryApi.getCurrent.mockResolvedValue({
      timestamp: '2026-11-22T13:17:28.605277+00:00',
      simulated: true,
      battery: { percentage: 41.3, voltage: 12.1, percent_source: 'voltage_estimate', stale: true, age_s: 60 },
      power: { battery_voltage: 12.1, battery_current: -2.0, battery_power: -24.2, timestamp: '2026-11-22T13:17:28.604953+00:00' },
      position: { latitude: 37.422, longitude: -122.084, accuracy: 0.6, satellites: 18, hdop: 0.5, rtk_status: 'RTK_FIXED', rtk_fallback_message: null },
      // On hardware today the IMU has no reading: null, never 0.0.
      imu: { roll: null, pitch: null, yaw: null, calibration: null, orientation_health: null },
    })
    wrapper = mount(TelemetryView)
    await flushPromises()
    const cards = wrapper.findAll('.metric-widget')
    const byLabel = (label: string) => cards.find((c) => c.text().includes(label))!
    expect(byLabel('RTK Fix').text()).toContain('RTK fixed')
    expect(byLabel('RTK Fix').get('[data-testid="metric-age"]').text()).toMatch(/s old$/)
    expect(byLabel('Satellites').text()).toContain('18')
    expect(byLabel('Battery Voltage').text()).toContain('12.1')
    expect(byLabel('Battery Voltage').get('[data-testid="metric-age"]').text()).toMatch(/^STALE/)
    expect(byLabel('Roll').get('[data-testid="metric-age"]').text()).toBe('No stream reported')
    // One row per component, however many rows the stream holds.
    expect(wrapper.findAll('.stream-table tbody tr')).toHaveLength(1)
    // No roll or pitch reading: the tilt warning stays up.
    expect(wrapper.find('[data-testid="tilt-warning"]').exists()).toBe(true)
    expect((apiClient as any).getTelemetryStream).toHaveBeenCalledWith({ limit: 50 })
    delete (apiClient as any).getTelemetryStream
  })
})

describe('mission reasons', () => {
  beforeEach(() => setActivePinia(createPinia()))
  it('every MissionReason the backend defines has plain words; an unknown one is never shown raw', () => {
    // backend/src/models/mission.py MissionReason, 2026-11-22.
    const backendEnum = ['estop', 'operator', 'engine_not_running', 'not_authorized', 'geofence', 'resume_refused', 'invalid_state', 'attestation_required', 'not_moving', 'interlock', 'obstacle_sensor_unavailable', 'error']
    expect([...MISSION_REASONS].sort()).toEqual([...backendEnum].sort())
    for (const reason of backendEnum) {
      const words = missionReasonWords(reason)
      expect(words, reason).not.toContain('_')
      expect(words, reason).not.toBe(reason)
      expect(words.length, reason).toBeGreaterThan(10)
    }
    expect(missionReasonWords('not_authorized')).toBe('The tractor is not authorised')
    expect(missionReasonWords('brand_new_reason')).toBe('Stopped (brand new reason)')
  })
  it('the store exposes the backend’s own reason for the current mission, and none when it sends none', () => {
    const store = useMissionStore()
    store.currentMission = { id: 'm1', name: 'Front', waypoints: [], created_at: '' } as any
    store.statuses = { m1: { mission_id: 'm1', status: 'paused', completion_percentage: 0 } }
    expect(store.currentReason).toBeNull()
    store.statuses = {
      m1: { mission_id: 'm1', status: 'paused', completion_percentage: 0, pause_reason: 'resume_refused', failure_reason: null, reason_detail: 'Cannot resume: the engine is not running.' },
    }
    expect(store.currentReason).toEqual({ pause: 'resume_refused', failure: null, detail: 'Cannot resume: the engine is not running.' })
    store.statuses = { m1: { mission_id: 'm1', status: 'failed', completion_percentage: 0, failure_reason: 'engine_not_running', reason_detail: 'x' } }
    expect(store.currentReason).toMatchObject({ failure: 'engine_not_running' })
  })
})
