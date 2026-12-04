// /diagnostics (GET /api/v2/diagnostics/summary): loading, error with Retry, the SIM flag, a
// service the backend cannot read shown as "Not available" with its reason, the E-stop latch,
// the safety events (with an honest empty state and the backend's note), and an uptime that
// counts on without a request every second.
import { mount, flushPromises } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import DiagnosticsView from '@/views/DiagnosticsView.vue'
import * as apiModule from '@/services/api'

const NOTE = 'E-stop clears are not recorded anywhere, so no estop_clear event can appear.'
function summary(over: Record<string, any> = {}) {
  return {
    backend: {
      version: '2.0.0',
      commit: 'abcdef1234567890',
      uptime_s: 3600,
      sim_mode: true,
      pid: 7,
      python: '3.11.9',
    },
    services: [
      {
        id: 'camera',
        name: 'Camera',
        state: 'unknown',
        detail: 'The camera service is not running or cannot be reached.',
        available: false,
        source: 'camera_ipc_client',
      },
      {
        id: 'gps',
        name: 'GPS',
        state: 'online',
        detail: 'gps_mode=lc29h_uart',
        available: true,
        source: 'sensor_manager.gps',
      },
      {
        id: 'telemetry',
        name: 'Telemetry stream',
        state: 'idle',
        detail: null,
        available: true,
        source: 'websocket_hub',
      },
      {
        id: 'imu',
        name: 'IMU',
        state: 'something_new',
        detail: null,
        available: true,
        source: 'sensor_manager.imu',
      },
      // Available, but the backend holds "unknown": the same "Not available" presentation.
      {
        id: 'power',
        name: 'Power monitor',
        state: 'unknown',
        detail: null,
        available: true,
        source: 'sensor_manager.power',
      },
    ],
    estop: { latched: false, reason: null },
    safety_events: [],
    safety_events_note: NOTE,
    generated_at: '2026-11-22T10:00:00+00:00',
    ...over,
  }
}

function api(answer: () => unknown) {
  const get = vi.fn(async (url: string) => {
    if (url.startsWith('/api/v2/diagnostics/logs')) {
      return {
        data: {
          file: 'current',
          exists: false,
          size_bytes: 0,
          lines: [],
          next_before: null,
          truncated: false,
          redactions: 0,
          limits: { max_lines: 500, max_bytes_scanned: 1048576 },
          files: [],
        },
      }
    }
    const a = answer()
    if (a instanceof Error) throw a
    return { data: a }
  })
  vi.spyOn(apiModule, 'useApiService').mockReturnValue({
    get,
    put: vi.fn(),
    post: vi.fn(),
    delete: vi.fn(),
  } as any)
  return get
}
const summaryCalls = (get: ReturnType<typeof vi.fn>) =>
  get.mock.calls.filter((c) => c[0] === '/api/v2/diagnostics/summary').length

describe('DiagnosticsView', () => {
  beforeEach(() => vi.restoreAllMocks())
  afterEach(() => vi.useRealTimers())

  it('shows a loading state, then the backend block with the SIM flag', async () => {
    let resolve!: (v: unknown) => void
    const pending = new Promise((r) => (resolve = r))
    const get = vi.fn(async (url: string) =>
      url.includes('/logs')
        ? { data: { exists: false, lines: [], files: [] } }
        : { data: await pending }
    )
    vi.spyOn(apiModule, 'useApiService').mockReturnValue({ get } as any)
    const w = mount(DiagnosticsView)
    await flushPromises()
    expect(w.find('[data-testid="diag-loading"]').exists()).toBe(true)
    resolve(summary())
    await flushPromises()
    expect(w.find('[data-testid="diag-loading"]').exists()).toBe(false)
    expect(w.get('[data-testid="diag-version"]').text()).toBe('2.0.0')
    expect(w.get('[data-testid="diag-commit"]').text()).toBe('abcdef123456')
    expect(w.get('[data-testid="diag-sim"]').attributes('data-tone')).toBe('sim')
    expect(w.get('[data-testid="diag-mode"]').text()).toContain('Simulated')
    expect(w.get('[data-testid="diag-mode"] [data-tone]').attributes('data-tone')).toBe('sim')
  })

  it('real hardware is said in words and never wears the SIM marker', async () => {
    api(() => summary({ backend: { ...summary().backend, sim_mode: false } }))
    const w = mount(DiagnosticsView)
    await flushPromises()
    expect(w.find('[data-testid="diag-sim"]').exists()).toBe(false)
    expect(w.get('[data-testid="diag-mode"]').text()).toContain('Real hardware')
  })

  it('a failed read is an error with Retry, and nothing is shown as fine', async () => {
    let fail = true
    api(() =>
      fail
        ? Object.assign(new Error('x'), { response: { status: 500, data: { detail: 'boom' } } })
        : summary()
    )
    const w = mount(DiagnosticsView)
    await flushPromises()
    expect(w.get('[data-testid="diag-error"]').text()).toContain('boom')
    expect(w.get('[data-testid="diag-error"]').text()).toContain('Nothing is shown as fine')
    expect(w.find('[data-testid="diag-services"]').exists()).toBe(false)
    fail = false
    await w.get('[data-testid="diag-retry"]').trigger('click')
    await flushPromises()
    expect(w.find('[data-testid="diag-error"]').exists()).toBe(false)
    expect(w.find('[data-testid="diag-services"]').exists()).toBe(true)
  })

  it('shows each service as the backend holds it; unavailable and unknown states are never green', async () => {
    api(() => summary())
    const w = mount(DiagnosticsView)
    await flushPromises()
    const state = (id: string) =>
      w.get(`[data-testid="diag-service-${id}"] [data-testid="diag-service-state"]`)
    expect(state('camera').text()).toContain('Not available')
    expect(state('camera').attributes('data-tone')).toBe('unknown')
    expect(
      w.get('[data-testid="diag-service-camera"] [data-testid="diag-service-reason"]').text()
    ).toContain('not running')
    expect(state('gps').text()).toContain('online')
    expect(state('gps').attributes('data-tone')).toBe('ok')
    expect(state('telemetry').attributes('data-tone')).toBe('warn')
    // A state string this page does not know is shown verbatim, as unknown.
    expect(state('imu').text()).toContain('something new')
    expect(state('imu').attributes('data-tone')).toBe('unknown')
    expect(state('power').text()).toContain('Not available')
    expect(state('power').attributes('data-tone')).toBe('unknown')
    expect(
      w.get('[data-testid="diag-service-power"] [data-testid="diag-service-reason"]').text()
    ).toContain('holds no state')
  })

  it('the E-stop latch and its reason, and safety events or an honest empty state with the note', async () => {
    api(() => summary())
    const empty = mount(DiagnosticsView)
    await flushPromises()
    expect(empty.get('[data-testid="diag-estop-state"]').text()).toContain('Not latched')
    expect(empty.get('[data-testid="diag-events-empty"]').text()).toContain(
      'No safety event is recorded'
    )
    expect(empty.get('[data-testid="diag-events-note"]').text()).toBe(NOTE)

    api(() =>
      summary({
        estop: { latched: true, reason: 'operator pressed E-stop' },
        safety_events: [
          {
            at: '2026-11-22T09:59:00+00:00',
            kind: 'estop_trigger',
            reason: null,
            detail: 'audit action control.emergency_stop',
            source: 'audit_log',
          },
          {
            at: null,
            kind: 'interlock_activate',
            reason: 'tilt',
            detail: 'interlock state active',
            source: 'safety_monitor',
          },
        ],
      })
    )
    const latched = mount(DiagnosticsView)
    await flushPromises()
    expect(latched.get('[data-testid="diag-estop-state"]').text()).toContain('Latched')
    expect(latched.get('[data-testid="diag-estop"]').attributes('data-tone')).toBe('fault')
    expect(latched.get('[data-testid="diag-estop-reason"]').text()).toContain(
      'operator pressed E-stop'
    )
    const events = latched.findAll('[data-testid="diag-event"]')
    expect(events.map((e) => e.text().split('\n')[0])).toHaveLength(2)
    expect(events[0].text()).toContain('E-stop triggered')
    expect(events[1].text()).toContain('Interlock on')
    expect(events[1].text()).toContain('time not recorded')
  })

  it('uptime ticks on a client clock without asking the backend every second', async () => {
    vi.useFakeTimers()
    const get = api(() => summary())
    const w = mount(DiagnosticsView)
    await flushPromises()
    expect(w.get('[data-testid="diag-uptime"]').text()).toBe('01:00:00')
    await vi.advanceTimersByTimeAsync(5000)
    expect(w.get('[data-testid="diag-uptime"]').text()).toBe('01:00:05')
    expect(summaryCalls(get)).toBe(1)
    w.unmount()
  })

  it('an unreadable commit or uptime is "Not available" with the backend reason', async () => {
    api(() =>
      summary({
        backend: {
          ...summary().backend,
          commit: null,
          commit_note: 'No readable .git next to the backend (OSError).',
          uptime_s: null,
          uptime_source: 'no uptime clock could be read',
        },
      })
    )
    const w = mount(DiagnosticsView)
    await flushPromises()
    expect(w.get('[data-testid="diag-commit"]').text()).toContain('Not available')
    expect(w.get('[data-testid="diag-commit"]').text()).toContain('No readable .git')
    expect(w.get('[data-testid="diag-uptime"]').text()).toContain('no uptime clock could be read')
  })
})
