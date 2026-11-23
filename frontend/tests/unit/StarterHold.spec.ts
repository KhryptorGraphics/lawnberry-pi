// The hold-to-crank control, driven the way a finger, a mouse and a keyboard
// drive it. Every way the hold can end calls stop exactly once.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { mount, type VueWrapper } from '@vue/test-utils'
import { nextTick } from 'vue'
import { createPinia, setActivePinia } from 'pinia'
import StarterHold from '@/components/tractor/StarterHold.vue'
import * as api from '@/services/api'
import { deriveInterlocks, unmet } from '@/utils/tractorInterlocks'
import { makeTractorState, starterOk } from './helpers/tractorFixtures'

let wrapper: VueWrapper | null = null

function pointer(
  type: string,
  { pointerId = 1, x = 10, y = 10, buttons = 1, pointerType = 'touch' } = {}
) {
  const e = new MouseEvent(type, { bubbles: true, clientX: x, clientY: y, buttons })
  Object.defineProperty(e, 'pointerId', { value: pointerId })
  Object.defineProperty(e, 'pointerType', { value: pointerType })
  return e
}

async function flush() {
  await nextTick()
  await vi.advanceTimersByTimeAsync(0)
  await nextTick()
}

function mountHold(props: Record<string, unknown> = {}) {
  setActivePinia(createPinia())
  wrapper = mount(StarterHold, {
    attachTo: document.body,
    props: {
      state: makeTractorState({ authorized: true }),
      lockReason: null,
      startBlockers: [],
      ...props,
    },
  })
  const button = wrapper.get('[data-testid="starter-hold"]')
  // Give the button a real box so "slid off" can be tested (jsdom has no layout).
  vi.spyOn(button.element, 'getBoundingClientRect').mockReturnValue({
    left: 0,
    top: 0,
    right: 100,
    bottom: 100,
    width: 100,
    height: 100,
    x: 0,
    y: 0,
    toJSON: () => ({}),
  } as DOMRect)
  return { wrapper, button }
}

async function holdDown(button: ReturnType<typeof mountHold>['button']) {
  button.element.dispatchEvent(pointer('pointerdown'))
  await flush()
}

describe('StarterHold', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.mocked(api.tractorStarterStart).mockResolvedValue(starterOk())
    vi.mocked(api.tractorStarterKeepalive).mockResolvedValue(starterOk({ crank_elapsed_s: 0.3 }))
    vi.mocked(api.tractorStarterStop).mockResolvedValue(
      starterOk({ cranking: false, crank_end_reason: 'released', engine: 'running' })
    )
  })
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
    vi.useRealTimers()
  })

  it('does not start on mount, on focus, or on a plain click without a hold', async () => {
    const { button } = mountHold()
    await button.trigger('click')
    button.element.dispatchEvent(new Event('focus'))
    await flush()
    expect(api.tractorStarterStart).not.toHaveBeenCalled()
  })

  describe('pointer', () => {
    it('starts on press, keeps alive while held, and stops once on release', async () => {
      const { button } = mountHold()
      await holdDown(button)
      expect(api.tractorStarterStart).toHaveBeenCalledTimes(1)
      expect(button.attributes('aria-pressed')).toBe('true')

      await vi.advanceTimersByTimeAsync(1000)
      expect(vi.mocked(api.tractorStarterKeepalive).mock.calls.length).toBe(4)

      window.dispatchEvent(pointer('pointerup'))
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
      expect(button.attributes('aria-pressed')).toBe('false')

      const calls = vi.mocked(api.tractorStarterKeepalive).mock.calls.length
      await vi.advanceTimersByTimeAsync(1000)
      expect(vi.mocked(api.tractorStarterKeepalive).mock.calls.length).toBe(calls)
    })

    it('a tap: finger up before the start reply leaves nothing cranking', async () => {
      let resolveStart!: (r: unknown) => void
      vi.mocked(api.tractorStarterStart).mockReturnValue(
        new Promise((r) => (resolveStart = r)) as never
      )
      const { button } = mountHold()

      button.element.dispatchEvent(pointer('pointerdown'))
      window.dispatchEvent(pointer('pointerup'))
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)

      resolveStart(starterOk())
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(2) // the late "cranking" reply is stopped too
      await vi.advanceTimersByTimeAsync(2000)
      expect(api.tractorStarterKeepalive).not.toHaveBeenCalled()
      expect(wrapper!.find('[data-testid="crank-meter"]').exists()).toBe(false)
    })

    it('pointercancel (the browser took the gesture) stops once', async () => {
      const { button } = mountHold()
      await holdDown(button)
      window.dispatchEvent(pointer('pointercancel'))
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('stops once when the finger slides off the button, and not while it moves inside', async () => {
      const { button } = mountHold()
      await holdDown(button)

      window.dispatchEvent(pointer('pointermove', { x: 50, y: 50 }))
      await flush()
      expect(api.tractorStarterStop).not.toHaveBeenCalled()

      window.dispatchEvent(pointer('pointermove', { x: 400, y: 400 }))
      window.dispatchEvent(pointer('pointermove', { x: 420, y: 420 }))
      window.dispatchEvent(pointer('pointerup', { x: 420, y: 420 }))
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('stops when a mouse is released outside the window (a move with no button down)', async () => {
      const { button } = mountHold()
      button.element.dispatchEvent(pointer('pointerdown', { pointerType: 'mouse' }))
      await flush()
      window.dispatchEvent(
        pointer('pointermove', { pointerType: 'mouse', buttons: 0, x: 50, y: 50 })
      )
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('ignores a second finger: it neither restarts nor releases the hold', async () => {
      const { button } = mountHold()
      await holdDown(button)

      button.element.dispatchEvent(pointer('pointerdown', { pointerId: 2 }))
      window.dispatchEvent(pointer('pointerup', { pointerId: 2 }))
      await flush()
      expect(api.tractorStarterStart).toHaveBeenCalledTimes(1)
      expect(api.tractorStarterStop).not.toHaveBeenCalled()

      window.dispatchEvent(pointer('pointerup', { pointerId: 1 }))
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('ignores a right mouse button', async () => {
      const { button } = mountHold()
      const e = pointer('pointerdown', { pointerType: 'mouse' })
      Object.defineProperty(e, 'button', { value: 2 })
      button.element.dispatchEvent(e)
      await flush()
      expect(api.tractorStarterStart).not.toHaveBeenCalled()
    })

    it('works again after a release, with no reload', async () => {
      const { button } = mountHold()
      await holdDown(button)
      window.dispatchEvent(pointer('pointerup'))
      await flush()
      await holdDown(button)
      expect(api.tractorStarterStart).toHaveBeenCalledTimes(2)
      window.dispatchEvent(pointer('pointerup'))
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(2)
    })
  })

  describe('keyboard', () => {
    it('Space held is a hold: key repeat is not a new press, keyup stops once', async () => {
      const { button } = mountHold()
      await button.trigger('keydown', { key: ' ' })
      await flush()
      await button.trigger('keydown', { key: ' ', repeat: true })
      await button.trigger('keydown', { key: ' ', repeat: true })
      await flush()
      expect(api.tractorStarterStart).toHaveBeenCalledTimes(1)

      await button.trigger('keyup', { key: ' ' })
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('Enter works the same', async () => {
      const { button } = mountHold()
      await button.trigger('keydown', { key: 'Enter' })
      await flush()
      await button.trigger('keyup', { key: 'Enter' })
      await flush()
      expect(api.tractorStarterStart).toHaveBeenCalledTimes(1)
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('losing focus mid-hold stops it once', async () => {
      const { button } = mountHold()
      await button.trigger('keydown', { key: ' ' })
      await flush()
      await button.trigger('blur')
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('other keys do nothing', async () => {
      const { button } = mountHold()
      await button.trigger('keydown', { key: 'a' })
      await flush()
      expect(api.tractorStarterStart).not.toHaveBeenCalled()
    })
  })

  describe('every other way the hold can end', () => {
    it('window blur', async () => {
      const { button } = mountHold()
      await holdDown(button)
      window.dispatchEvent(new Event('blur'))
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('page hidden, sent as a keepalive fetch', async () => {
      const { button } = mountHold()
      await holdDown(button)
      Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true })
      document.dispatchEvent(new Event('visibilitychange'))
      Object.defineProperty(document, 'visibilityState', { value: 'visible', configurable: true })
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
      expect(api.tractorStarterStop).toHaveBeenCalledWith({ beacon: true })
    })

    it('route change or unmount', async () => {
      const { button } = mountHold()
      await holdDown(button)
      wrapper!.unmount()
      wrapper = null
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('E-stop latching while held', async () => {
      const { button } = mountHold()
      await holdDown(button)
      await wrapper!.setProps({
        state: makeTractorState({ authorized: false, emergency_stop_active: true }),
        startBlockers: unmet(
          deriveInterlocks(makeTractorState({ emergency_stop_active: true })),
          'start'
        ),
      })
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
      expect(button.attributes('disabled')).toBeDefined()
    })

    it('the link going stale while held (a lock with no interlock row)', async () => {
      const { button } = mountHold()
      await holdDown(button)
      await wrapper!.setProps({
        lockReason: 'Telemetry is stale. Locked until the mower reports again.',
      })
      await flush()
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
    })

    it('a request failure (no answer to the keepalive)', async () => {
      vi.mocked(api.tractorStarterKeepalive).mockRejectedValue(new Error('timeout'))
      const { button } = mountHold()
      await holdDown(button)
      await vi.advanceTimersByTimeAsync(300)
      expect(api.tractorStarterStop).toHaveBeenCalledTimes(1)
      expect(wrapper!.get('[data-testid="starter-failure"]').text()).toContain(
        'Lost contact with the mower'
      )
    })
  })

  describe('what the operator sees', () => {
    it('says it needs a person at the mower with both levers in park, before anything is pressed', () => {
      mountHold()
      const note = wrapper!.get('[data-testid="starter-note"]').text()
      expect(note).toContain('person at the mower')
      expect(note).toContain('PARK')
    })

    it('shows cranking time against the maximum while held', async () => {
      const { button } = mountHold()
      await holdDown(button)
      await vi.advanceTimersByTimeAsync(2000)
      expect(button.text()).toContain('CRANKING')
      expect(button.text()).toMatch(/\d\.\d s of 5\.0 s/)
      const meter = wrapper!.get('[data-testid="crank-meter"]')
      expect(meter.attributes('role')).toBe('progressbar')
      expect(meter.attributes('aria-valuemax')).toBe('5')
    })

    it('shows the backend reason when the start is refused, and the rest countdown', async () => {
      vi.mocked(api.tractorStarterStart).mockResolvedValue({
        status: 'rejected',
        reason: 'starter resting (6.0 s left)',
      })
      const { button } = mountHold()
      await holdDown(button)
      expect(wrapper!.get('[data-testid="starter-rest"]').text()).toContain(
        '6.0 s until the next crank is allowed'
      )

      await vi.advanceTimersByTimeAsync(2000)
      expect(wrapper!.get('[data-testid="starter-rest"]').text()).toContain('4.0 s')
    })

    it("shows a refusal reason in the backend's words", async () => {
      vi.mocked(api.tractorStarterStart).mockResolvedValue({
        status: 'rejected',
        reason: 'blade/PTO must be disengaged to start',
      })
      const { button } = mountHold()
      await holdDown(button)
      expect(wrapper!.get('[data-testid="starter-refusal"]').text()).toContain(
        'blade/PTO must be disengaged to start'
      )
    })

    it('disables the control and lists EVERY unmet interlock in plain words', async () => {
      const state = makeTractorState({ authorized: true, left_lever: 0.5, blade_engaged: true })
      const { button } = mountHold({
        state,
        startBlockers: unmet(deriveInterlocks(state), 'start'),
      })
      expect(button.attributes('disabled')).toBeDefined()
      expect(button.text()).toContain('CANNOT CRANK')
      const list = wrapper!.get('[data-testid="starter-blockers"]').text()
      expect(list).toContain('Both drive levers neutral: not met')
      expect(list).toContain('Blade (PTO) off: not met')

      button.element.dispatchEvent(pointer('pointerdown'))
      await flush()
      expect(api.tractorStarterStart).not.toHaveBeenCalled()
    })

    it('says plainly that the engine state is assumed, with no sensor', () => {
      mountHold({ state: makeTractorState({ engine: 'running', engine_running: true }) })
      expect(wrapper!.get('[data-testid="engine-badge"]').text()).toBe('RUNNING (ASSUMED)')
    })

    it('reports how the last crank ended', () => {
      mountHold({
        state: makeTractorState({ crank_id: 2, last_crank_s: 5, crank_end_reason: 'max_time' }),
      })
      expect(wrapper!.get('[data-testid="starter-last"]').text()).toBe(
        'Last crank: 5.0 s, the maximum crank time was reached.'
      )
    })

    it('says what "Mark engine off" does and does not do', async () => {
      mountHold()
      expect(wrapper!.text()).toContain('Nothing can stop the engine from software')
      await wrapper!.get('[data-testid="engine-off"]').trigger('click')
      expect(wrapper!.emitted('engine-off')).toHaveLength(1)
    })
  })
})
