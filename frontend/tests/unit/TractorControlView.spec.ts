// The Manual Control page wired to the real Pinia stores, with only the network
// boundary (services/api, services/websocket) mocked. See vitest.setup.ts.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import TractorControlView from '@/views/TractorControlView.vue'
import { useConfirmStore } from '@/stores/confirm'
import { useTractorStore } from '@/stores/tractor'
import apiClient from '@/services/api'
import * as api from '@/services/api'
import type { TractorState } from '@/types/control'
import type { SafetyStatus } from '@/types/system'
import { makeTractorState } from './helpers/tractorFixtures'
import { HOLD_MS, RESEND_MS } from '@/composables/useCommandSender'

let wrapper: VueWrapper | null = null
// The pinia this test's page was mounted with. Stores are read from it by name, never from "whichever
// pinia is active": something async during mount can leave a different one active, and the test would
// then be holding a store the page never used (the confirm dialog it waits for would never appear).
let testPinia: ReturnType<typeof createPinia>

function wsCallbacks(topic: string): Array<{ callback: (data: any) => void }> {
  const instances = (globalThis as any).__wsMockInstances as Array<{
    topicCallbacks: Map<string, any[]>
  }>
  return instances.flatMap((entry) => entry.topicCallbacks.get(topic) ?? [])
}

async function mountView(overrides: Partial<TractorState> = {}, safety: Partial<SafetyStatus> = {}) {
  vi.mocked(api.getTractorState).mockResolvedValue(makeTractorState(overrides))
  vi.mocked(api.getSafetyStatus).mockResolvedValue({
    battery_percentage: 0,
    navigation_state: 'idle',
    safety_status: {
      emergency_stop_active: false,
      tilt_detected: false,
      obstacle_detected: false,
      blade_safety_ok: true,
      safety_interlocks: [],
      ...safety,
    },
    motor_status: 'idle',
    last_updated: new Date().toISOString(),
  })
  apiClient.get.mockResolvedValue({ data: {} })
  apiClient.post.mockResolvedValue({ data: {} })
  wrapper = mount(TractorControlView, { attachTo: document.body })
  await flushPromises()
  return wrapper
}

const byId = (id: string) => wrapper!.get(`[data-testid="${id}"]`)
const slider = (id: string) => byId(id).element as HTMLInputElement
const sliderDisabled = (id: string) => slider(id).disabled
const text = (id: string) => byId(id).text()

// Lever and throttle writes are re-sent while a slider is held (the mower's command deadman,
// useCommandSender RESEND_MS). Every test that drags runs on a fake clock installed before the
// page mounts, so a re-send happens only when the test advances time, never because the
// machine was slow (flushPromises uses setImmediate, which is not faked).
function fakeClock() {
  vi.useFakeTimers({
    toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout', 'Date'],
  })
}

// Leaving the page still sends neutral for a held lever, and the sender keeps retrying a neutral
// that failed (NEUTRAL_RETRY_MS) after the page is gone. Those retries call the shared `api`
// mocks, so one left on a clock would land in the NEXT test's call counts (seen under CPU
// load: a stray `tractorLeftLever(0)` inside the re-send test). Settle the unmount's
// promises on the test's own fake clock, then drop what that clock still holds.
async function drainUnmountedSender() {
  await flushPromises()
  if (vi.isFakeTimers()) vi.clearAllTimers()
}

async function drag(id: string, value: number) {
  const el = byId(id)
  ;(el.element as HTMLInputElement).value = String(value)
  await el.trigger('input')
}

describe('TractorControlView', () => {
  beforeEach(() => {
    testPinia = createPinia()
    setActivePinia(testPinia)
    vi.clearAllMocks()
    localStorage.clear()
    vi.mocked(api.tractorLeftLever).mockResolvedValue({ status: 'ok' })
    vi.mocked(api.tractorRightLever).mockResolvedValue({ status: 'ok' })
    vi.mocked(api.tractorThrottle).mockResolvedValue({ status: 'ok' })
    vi.mocked(api.tractorBlade).mockResolvedValue({ status: 'ok' })
  })
  afterEach(async () => {
    wrapper?.unmount()
    wrapper = null
    await drainUnmountedSender()
    const instances = (globalThis as any).__wsMockInstances as Array<any>
    if (instances) instances.length = 0
    vi.useRealTimers()
  })

  describe('loading and live state', () => {
    it('reads the state once on mount and does not poll', async () => {
      vi.useFakeTimers({
        toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout', 'Date'],
      })
      await mountView({ left_lever: 0.4, right_lever: -0.6, throttle: 0.6, authorized: true })

      expect(api.getTractorState).toHaveBeenCalledTimes(1)
      expect(Number(slider('left-lever-slider').value)).toBeCloseTo(0.4)
      expect(Number(slider('right-lever-slider').value)).toBeCloseTo(-0.6)

      await vi.advanceTimersByTimeAsync(10_000)
      expect(api.getTractorState).toHaveBeenCalledTimes(1) // the 1.5 s poll loop is gone
    })

    it('shows unknown, never "ok", before the mower has answered', async () => {
      vi.mocked(api.getTractorState).mockRejectedValue(new Error('down'))
      apiClient.get.mockResolvedValue({ data: {} })
      wrapper = mount(TractorControlView, { attachTo: document.body })
      await flushPromises()

      expect(byId('banner-unknown').text()).toContain('did not answer')
      expect(text('fact-estop')).toBe('unknown')
      expect(sliderDisabled('left-lever-slider')).toBe(true)
      expect(byId('left-lever-slider-disabled-reason').text()).toContain('No state from the mower')
    })

    // Without the backend's own list the page derives the rows; null is "nothing measures it".
    it('never shows tilt or obstacle as met when nothing measures them', async () => {
      await mountView({}, { tilt_detected: null, obstacle_detected: null })

      for (const id of ['interlock-tilt', 'interlock-obstacle']) {
        expect(byId(id).text()).toContain('Not known yet')
      }
    })

    it('follows the mower from a telemetry.tractor tick, including an equal timestamp', async () => {
      await mountView({ authorized: true })
      const later = new Date(2026, 0, 1, 12, 0, 5).toISOString()
      const tick = (left: number, last_updated = later) =>
        wsCallbacks('telemetry.tractor').forEach((e) =>
          e.callback({
            tractor: makeTractorState({ authorized: true, left_lever: left, last_updated }),
            source: 'hardware',
          })
        )

      tick(0.75)
      await flushPromises()
      expect(Number(slider('left-lever-slider').value)).toBeCloseTo(0.75)

      tick(0.25) // same last_updated: the backend does not bump it for every change
      await flushPromises()
      expect(Number(slider('left-lever-slider').value)).toBeCloseTo(0.25)
    })

    it('draws one picture of the machine: levers, throttle, blade, engine, authorisation, E-stop, platform', async () => {
      await mountView({
        authorized: true,
        left_lever: 0.4,
        right_lever: -0.2,
        throttle: 0.6,
        blade_engaged: true,
        engine: 'running',
        engine_running: true,
        moving: true,
      })
      expect(text('fact-left')).toBe('forward 0.40')
      expect(text('fact-right')).toBe('reverse 0.20')
      expect(text('fact-throttle')).toBe('60 %')
      expect(text('fact-blade')).toBe('ENGAGED')
      expect(text('fact-engine')).toBe('assumed running, no engine switch')
      expect(text('fact-authorised')).toBe('authorised')
      expect(text('fact-estop')).toBe('clear')
      expect(text('fact-enabled')).toBe('enabled in config')
      expect(byId('engine-assumed').text()).toContain('no engine-run switch')
    })

    it("shows the mower's last refusal", async () => {
      await mountView({ interlock_reason: 'engine must be running to engage blade' })
      expect(text('last-refusal')).toContain('engine must be running to engage blade')
    })
  })

  describe('locks, each with its reason on screen', () => {
    it('disabled in config: says so prominently and disables everything the backend would refuse', async () => {
      await mountView({ enabled: false, authorized: false })

      expect(text('banner-disabled')).toContain('Tractor disabled in config')
      expect(text('banner-disabled')).toContain('enabled: false')
      for (const id of ['left-lever-slider', 'right-lever-slider', 'throttle-slider']) {
        expect(sliderDisabled(id)).toBe(true)
      }
      expect((byId('neutral-both').element as HTMLButtonElement).disabled).toBe(true)
      expect((byId('authorise-toggle').element as HTMLButtonElement).disabled).toBe(true)
      expect((byId('blade-toggle').element as HTMLButtonElement).disabled).toBe(true)
      expect(text('left-lever-slider-disabled-reason')).toBe('Disabled in config.')
      expect(text('fact-enabled')).toBe('DISABLED in config')
    })

    it('disabled in config: Revoke and Mark engine off stay available (the backend always accepts them)', async () => {
      await mountView({ enabled: false, authorized: true })
      expect((byId('authorise-toggle').element as HTMLButtonElement).disabled).toBe(false)
      expect((byId('engine-off').element as HTMLButtonElement).disabled).toBe(false)
    })

    it('not authorised: levers, throttle and blade are locked with the reason; Authorise is not', async () => {
      await mountView({ authorized: false })

      for (const id of ['left-lever-slider', 'right-lever-slider', 'throttle-slider']) {
        expect(sliderDisabled(id)).toBe(true)
        expect(text(`${id}-disabled-reason`)).toBe('Not authorised: press Authorise.')
      }
      expect(text('blade-lock')).toBe('Not authorised: press Authorise.')
      expect((byId('authorise-toggle').element as HTMLButtonElement).disabled).toBe(false)
      expect(text('authorise-toggle')).toBe('Authorise')
    })

    it('E-stop latched: locks drive, throttle and blade, and says how to recover', async () => {
      await mountView({ authorized: false, emergency_stop_active: true })

      expect(text('banner-estop')).toContain('E-stop latched')
      expect(text('banner-estop')).toContain('Clear the E-stop from the bar at the bottom')
      expect(sliderDisabled('left-lever-slider')).toBe(true)
      expect(text('left-lever-slider-disabled-reason')).toContain('E-stop latched')
      // The safe direction stays reachable.
      expect((byId('neutral-both').element as HTMLButtonElement).disabled).toBe(false)
      // The backend accepts an authorise under a latch; the page does not offer one, so a
      // clear can never leave the controls live.
      expect((byId('authorise-toggle').element as HTMLButtonElement).disabled).toBe(true)
      expect(wrapper!.text()).toContain('Clear it first, then authorise.')
    })

    it('stale telemetry: locks motion controls but leaves neutral and the E-stop path', async () => {
      await mountView({ authorized: true })
      const store = useTractorStore(testPinia)
      store.lastSeenAt = Date.now() - 10_000
      await new Promise((r) => setTimeout(r, 600)) // the page clock ticks every 500 ms
      await flushPromises()

      expect(byId('banner-stale').text()).toContain('Telemetry is stale')
      expect(sliderDisabled('left-lever-slider')).toBe(true)
      expect(text('left-lever-slider-disabled-reason')).toContain('Telemetry is stale')
      expect((byId('neutral-both').element as HTMLButtonElement).disabled).toBe(false)
      expect(text('fact-link')).toContain('STALE')
    })

    it('enables the sliders when authorised, clear, enabled and live', async () => {
      await mountView({ authorized: true })
      for (const id of ['left-lever-slider', 'right-lever-slider', 'throttle-slider']) {
        expect(sliderDisabled(id)).toBe(false)
      }
    })

    it('gives each slider an accessible name and a value text', async () => {
      await mountView({ authorized: true, left_lever: 0.4 })
      for (const id of ['left-lever-slider', 'right-lever-slider', 'throttle-slider']) {
        const input = byId(id)
        const label = wrapper!.find(`label[for="${input.attributes('id')}"]`)
        expect(label.exists()).toBe(true)
        expect(label.text().length).toBeGreaterThan(0)
        expect(input.attributes('aria-valuetext')).toBeTruthy()
      }
      expect(byId('left-lever-slider').attributes('aria-valuetext')).toBe('forward 0.40')
    })
  })

  describe('authorise', () => {
    it('calls authorise, and revoke when already authorised', async () => {
      await mountView({ authorized: false })
      vi.mocked(api.tractorAuthorize).mockResolvedValue({ status: 'authorized' })
      await byId('authorise-toggle').trigger('click')
      await flushPromises()
      expect(api.tractorAuthorize).toHaveBeenCalledWith(true)
      expect(text('authorise-toggle')).toBe('Revoke authorisation')

      vi.mocked(api.tractorAuthorize).mockResolvedValue({ status: 'revoked' })
      await byId('authorise-toggle').trigger('click')
      await flushPromises()
      expect(api.tractorAuthorize).toHaveBeenLastCalledWith(false)
    })

    it("shows the backend's reason next to the control when authorising is refused", async () => {
      await mountView({ authorized: false })
      vi.mocked(api.tractorAuthorize).mockRejectedValue({
        response: { status: 401, data: { detail: 'Operator authentication required' } },
      })
      await byId('authorise-toggle').trigger('click')
      await flushPromises()
      expect(text('refusal-auth')).toBe('Authorise: Operator authentication required')
    })
  })

  describe('levers: rate, final value, neutral', () => {
    // Faked before mounting: no timer of this page runs unless the test advances time.
    beforeEach(fakeClock)

    it('sends the first value at once and coalesces a drag to the final value', async () => {
      await mountView({ authorized: true })

      for (let i = 1; i <= 20; i++) {
        await drag('left-lever-slider', i / 20)
        await vi.advanceTimersByTimeAsync(10)
      }
      // One request per 150 ms at most: 20 input events in 200 ms are two requests.
      expect(api.tractorLeftLever).toHaveBeenCalledTimes(2)
      expect(api.tractorLeftLever).toHaveBeenNthCalledWith(1, 0.05, HOLD_MS)

      await vi.advanceTimersByTimeAsync(700)
      // the final value, intermediates dropped, then re-sent while the slider is held
      expect(api.tractorLeftLever).toHaveBeenLastCalledWith(1, HOLD_MS)
      expect(vi.mocked(api.tractorLeftLever).mock.calls.length).toBeLessThanOrEqual(5)
    })

    it('shows the backend reason next to the lever when a command is refused, and shows what the mower holds', async () => {
      await mountView({ authorized: true, left_lever: 0 })
      vi.mocked(api.tractorLeftLever).mockResolvedValue({
        status: 'rejected',
        reason: 'emergency stop active',
      })

      await drag('left-lever-slider', 0.5)
      await flushPromises()

      expect(text('left-lever-slider-refusal')).toBe('Refused by the mower: emergency stop active')
      expect(Number(slider('left-lever-slider').value)).toBe(0) // not left showing a lever the mower refused
    })

    it('shows that the command is not confirmed when there is no answer', async () => {
      await mountView({ authorized: true })
      vi.mocked(api.tractorLeftLever).mockRejectedValue(new Error('Network Error'))
      await drag('left-lever-slider', 0.5)
      await flushPromises()
      expect(text('left-lever-slider-refusal')).toContain(
        'no answer from the mower. It is not confirmed.'
      )
    })

    it('springs to neutral on release (the default) and sends neutral inside the quiet interval', async () => {
      await mountView({ authorized: true })
      await drag('left-lever-slider', 0.6)
      await byId('left-lever-slider').trigger('blur') // release
      await flushPromises()

      expect(api.tractorLeftLever).toHaveBeenNthCalledWith(1, 0.6, HOLD_MS)
      expect(api.tractorLeftLever).toHaveBeenNthCalledWith(2, 0, undefined)
      expect(Number(slider('left-lever-slider').value)).toBe(0)
    })

    it('holds the lever where it was left when spring-to-neutral is switched off, and sends the final value', async () => {
      await mountView({ authorized: true })
      await byId('spring-toggle').setValue(false)
      expect(localStorage.getItem('lb_lever_spring')).toBe('0')
      await drag('left-lever-slider', 0.6)
      await byId('left-lever-slider').trigger('blur')
      await flushPromises()
      await vi.advanceTimersByTimeAsync(3 * HOLD_MS)

      // Sent once, with its hold, and not re-sent after the release: the mower's command
      // deadman returns it to neutral within HOLD_MS (hold to run).
      expect(api.tractorLeftLever).toHaveBeenCalledTimes(1)
      expect(api.tractorLeftLever).toHaveBeenCalledWith(0.6, HOLD_MS)
    })

    it('re-sends a held slider once the resend interval passes, and never after it is released', async () => {
      await mountView({ authorized: true })
      await byId('spring-toggle').setValue(false)

      await drag('left-lever-slider', 0.6)
      await flushPromises()
      expect(api.tractorLeftLever).toHaveBeenCalledTimes(1)

      await vi.advanceTimersByTimeAsync(RESEND_MS - 1)
      expect(api.tractorLeftLever).toHaveBeenCalledTimes(1) // not before the interval
      await vi.advanceTimersByTimeAsync(2)
      expect(api.tractorLeftLever).toHaveBeenCalledTimes(2) // held: re-sent with its hold
      expect(api.tractorLeftLever).toHaveBeenLastCalledWith(0.6, HOLD_MS)

      await byId('left-lever-slider').trigger('blur') // release
      await flushPromises()
      const sent = vi.mocked(api.tractorLeftLever).mock.calls.length
      await vi.advanceTimersByTimeAsync(4 * HOLD_MS)
      expect(api.tractorLeftLever).toHaveBeenCalledTimes(sent) // released: never re-sent
    })

    it('spring-to-neutral is on by default and clearly labelled', async () => {
      await mountView({ authorized: true })
      const toggle = byId('spring-toggle').element as HTMLInputElement
      expect(toggle.checked).toBe(true)
      expect(wrapper!.text()).toContain('Spring to neutral on release.')
    })

    it('Escape sends the focused lever to neutral at once', async () => {
      await mountView({ authorized: true })
      await byId('spring-toggle').setValue(false)
      await drag('right-lever-slider', -0.4)
      await byId('right-lever-slider').trigger('keydown', { key: 'Escape' })
      await flushPromises()
      expect(api.tractorRightLever).toHaveBeenLastCalledWith(0, undefined)
    })

    it('"Both levers to neutral" sends left then right, one request at a time', async () => {
      await mountView({ authorized: true, left_lever: 0.8, right_lever: 0.8 })
      const order: string[] = []
      vi.mocked(api.tractorLeftLever).mockImplementation(
        async () => (order.push('left'), { status: 'ok' })
      )
      vi.mocked(api.tractorRightLever).mockImplementation(
        async () => (order.push('right'), { status: 'ok' })
      )

      await byId('neutral-both').trigger('click')
      await flushPromises()

      expect(order).toEqual(['left', 'right'])
      expect(api.tractorLeftLever).toHaveBeenCalledWith(0, undefined)
      expect(api.tractorRightLever).toHaveBeenCalledWith(0, undefined)
    })

    it('shows the reason next to "Both levers to neutral" when the backend refuses it', async () => {
      await mountView({ authorized: true, left_lever: 0.8 })
      vi.mocked(api.tractorLeftLever).mockRejectedValue({
        response: {
          status: 503,
          data: { detail: 'Tractor platform is disabled in config/tractor.yaml (enabled: false)' },
        },
      })
      await byId('neutral-both').trigger('click')
      await flushPromises()
      expect(text('refusal-neutral')).toContain('Tractor platform is disabled')
    })
  })

  describe('leaving the page', () => {
    // Faked before mounting: no timer of this page runs unless the test advances time.
    beforeEach(fakeClock)

    it('sends neutral for a lever the operator was still holding (spring on)', async () => {
      await mountView({ authorized: true })
      await drag('left-lever-slider', 0.6)
      vi.mocked(api.tractorLeftLever).mockClear()

      wrapper!.unmount()
      wrapper = null
      await flushPromises()

      expect(api.tractorLeftLever).toHaveBeenCalledWith(0, undefined)
    })

    it('sends nothing when no lever was being held, even if the mower\'s levers are off-centre (a mission may be driving)', async () => {
      await mountView({ authorized: true, left_lever: 0.5, right_lever: 0.5 })
      vi.mocked(api.tractorLeftLever).mockClear()
      vi.mocked(api.tractorRightLever).mockClear()

      wrapper!.unmount()
      wrapper = null
      await flushPromises()

      expect(api.tractorLeftLever).not.toHaveBeenCalled()
      expect(api.tractorRightLever).not.toHaveBeenCalled()
    })
  })

  describe('blade', () => {
    it('asks for confirmation before engaging and sends nothing until it is given', async () => {
      await mountView({ authorized: true, engine: 'running', engine_running: true })
      const confirm = useConfirmStore(testPinia)

      await byId('blade-toggle').trigger('click')
      await flushPromises()
      expect(confirm.pending?.title).toBe('Engage the blade?')
      expect(confirm.pending?.confirmLabel).toBe('Engage blade')
      expect(api.tractorBlade).not.toHaveBeenCalled()

      confirm.confirm()
      await flushPromises()
      expect(api.tractorBlade).toHaveBeenCalledWith(true)
    })

    it('does nothing when the confirmation is declined', async () => {
      await mountView({ authorized: true, engine: 'running', engine_running: true })
      const confirm = useConfirmStore(testPinia)
      await byId('blade-toggle').trigger('click')
      await flushPromises()
      confirm.cancel()
      await flushPromises()
      expect(api.tractorBlade).not.toHaveBeenCalled()
    })

    it('disengages with no confirmation, even after a revoke or while not authorised', async () => {
      await mountView({
        authorized: false,
        blade_engaged: true,
        engine: 'running',
        engine_running: true,
      })
      const confirm = useConfirmStore(testPinia)
      const button = byId('blade-toggle')
      expect((button.element as HTMLButtonElement).disabled).toBe(false)
      expect(button.text()).toBe('Disengage blade')

      await button.trigger('click')
      await flushPromises()
      expect(confirm.pending).toBeNull()
      expect(api.tractorBlade).toHaveBeenCalledWith(false)
    })

    it('shows the backend reason next to the blade control when engaging is refused', async () => {
      await mountView({ authorized: true, engine: 'running', engine_running: true })
      vi.mocked(api.tractorBlade).mockResolvedValue({
        status: 'rejected',
        reason: 'cannot engage blade while in reverse',
      })
      const confirm = useConfirmStore(testPinia)
      await byId('blade-toggle').trigger('click')
      await flushPromises()
      confirm.confirm()
      await flushPromises()
      expect(text('refusal-blade')).toBe(
        'Engage blade refused by the mower: cannot engage blade while in reverse'
      )
    })

    it('says why the blade cannot engage yet, in plain words', async () => {
      await mountView({ authorized: true, engine: 'off', engine_running: false })
      expect(text('blade-blockers')).toContain('The engine is not marked running. Crank it first.')
      expect(byId('blade-lock').text()).toContain('cannot engage yet')
    })
  })

  describe('interlocks and tilt', () => {
    it('lists every unmet interlock, not one string', async () => {
      await mountView({ authorized: false, left_lever: 0.5, blade_engaged: true })
      // There is no crank, so the lever and blade rows that only gated it are gone; what
      // holds the blade now is authorisation and the engine mark.
      for (const id of ['authorised', 'engine-running']) {
        expect(byId(`interlock-${id}`).attributes('data-state')).toBe('unmet')
      }
      expect(byId('interlock-platform').attributes('data-state')).toBe('met')
      expect(text('interlock-count')).toBe('2 NOT MET')
    })

    it('shows the IMU reading, says the tilt limit is not reported, and warns on an all-zero reading', async () => {
      await mountView({ authorized: true })
      wsCallbacks('telemetry.sensors').forEach((e) =>
        e.callback({ imu: { roll: 3.25, pitch: -1.5 }, source: 'hardware' })
      )
      await flushPromises()
      expect(text('tilt-roll')).toBe('3.3°')
      expect(text('tilt-pitch')).toBe('-1.5°')
      expect(text('tilt-limit')).toBe('not reported by the backend')
      expect(wrapper!.find('[data-testid="tilt-warning"]').exists()).toBe(false)

      wsCallbacks('telemetry.sensors').forEach((e) =>
        e.callback({ imu: { roll: 0, pitch: 0 }, source: 'hardware' })
      )
      await flushPromises()
      expect(text('tilt-warning')).toContain('Tilt protection is not active on this hardware')
      expect(text('tilt-warning')).toContain('Do not read this as level')
    })

    it('takes a tilt interlock from a system.safety event', async () => {
      await mountView({ authorized: true })
      wsCallbacks('system.safety').forEach((e) =>
        e.callback({ action: 'activate', interlock: { interlock_type: 'tilt_detected' } })
      )
      await flushPromises()
      expect(byId('interlock-tilt').attributes('data-state')).toBe('unmet')
    })
  })

  describe('engine off', () => {
    it('marks the engine off and shows the reason when refused', async () => {
      await mountView({ authorized: true, engine: 'running', engine_running: true })
      vi.mocked(api.tractorStopEngine).mockRejectedValue(new Error('Network Error'))
      await byId('engine-off').trigger('click')
      await flushPromises()
      expect(api.tractorStopEngine).toHaveBeenCalledTimes(1)
      expect(text('refusal-engine-off')).toContain('no answer from the mower')
    })
  })

  describe('page content kept from before', () => {
    it('updates the GPS display from a telemetry.navigation tick', async () => {
      await mountView()
      wsCallbacks('telemetry.navigation').forEach((e) =>
        e.callback({ position: { latitude: 40.123456, longitude: -74.654321, satellites: 9 } })
      )
      await flushPromises()
      expect(wrapper!.text()).toContain('40.123456')
    })

    it('has exactly one page-level E-stop: the one in the shell dock, not a second here', async () => {
      await mountView({ authorized: true })
      expect(wrapper!.find('button[aria-label="Emergency stop"]').exists()).toBe(false)
    })
  })
})
