// The app-shell E-stop: calls the ONE emergencyStop() in services/api, shows
// the latch, never claims a stop the backend did not confirm, and clears only
// after an explicit confirmation.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'
import EStopControl from '@/components/shell/EStopControl.vue'
import { useConfirmStore } from '@/stores/confirm'
import { useTractorStore } from '@/stores/tractor'
import * as api from '@/services/api'

function tractorState(overrides: Record<string, unknown> = {}) {
  return {
    left_lever: 0, right_lever: 0, throttle: 0, blade_engaged: false, engine: 'off',
    enabled: true, emergency_stop_active: false, authorized: true, interlock_reason: null,
    last_updated: new Date(2026, 0, 1, 12, 0, 0).toISOString(),
    engine_running: false, moving: false, reversing: false,
    ...overrides,
  } as any
}

async function mountControl(initial = tractorState()) {
  vi.mocked(api.getTractorState).mockResolvedValue(initial)
  const wrapper = mount(EStopControl)
  await useTractorStore().fetchState()
  await flushPromises()
  return wrapper
}

const button = (w: ReturnType<typeof mount>) => w.find('[data-testid="estop-button"]')

describe('EStopControl', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  afterEach(() => {
    const instances = (globalThis as any).__wsMockInstances as Array<any>
    if (instances) instances.length = 0
  })

  it('is a named, enabled button', async () => {
    const wrapper = await mountControl()
    expect(button(wrapper).element.tagName).toBe('BUTTON')
    expect(button(wrapper).attributes('aria-label')).toBe('Emergency stop')
    expect((button(wrapper).element as HTMLButtonElement).disabled).toBe(false)
  })

  it('calls the one emergencyStop() function, once per press', async () => {
    const wrapper = await mountControl()
    vi.mocked(api.emergencyStop).mockResolvedValue({ status: 'emergency_stop' } as any)
    vi.mocked(api.getTractorState).mockResolvedValue(tractorState({ emergency_stop_active: true, authorized: false }))

    await button(wrapper).trigger('click')
    await flushPromises()

    expect(api.emergencyStop).toHaveBeenCalledTimes(1)
  })

  it('shows the latched state as an alert once the backend confirms it', async () => {
    const wrapper = await mountControl()
    expect(wrapper.find('[data-testid="estop-latched"]').exists()).toBe(false)
    vi.mocked(api.emergencyStop).mockResolvedValue({ status: 'emergency_stop' } as any)
    vi.mocked(api.getTractorState).mockResolvedValue(tractorState({ emergency_stop_active: true, authorized: false }))

    await button(wrapper).trigger('click')
    await flushPromises()

    const latched = wrapper.find('[data-testid="estop-latched"]')
    expect(latched.exists()).toBe(true)
    expect(latched.attributes('role')).toBe('alert')
    expect(latched.text()).toContain('E-stop latched')
  })

  it('says "not confirmed", never "latched", when the stop request fails', async () => {
    const wrapper = await mountControl()
    vi.mocked(api.emergencyStop).mockRejectedValue(new Error('timeout'))

    await button(wrapper).trigger('click')
    await flushPromises()

    const alert = wrapper.find('[data-testid="estop-unconfirmed"]')
    expect(alert.exists()).toBe(true)
    expect(alert.attributes('role')).toBe('alert')
    expect(wrapper.find('[data-testid="estop-latched"]').exists()).toBe(false)
    // Still pressable: the retry is the same button.
    expect((button(wrapper).element as HTMLButtonElement).disabled).toBe(false)
  })

  it('stays enabled while latched so the stop can be sent again', async () => {
    const wrapper = await mountControl(tractorState({ emergency_stop_active: true, authorized: false }))
    expect((button(wrapper).element as HTMLButtonElement).disabled).toBe(false)
  })

  it('does not clear without confirmation', async () => {
    const wrapper = await mountControl(tractorState({ emergency_stop_active: true, authorized: false }))

    await wrapper.find('[data-testid="estop-clear"]').trigger('click')
    await flushPromises()
    const confirm = useConfirmStore()
    expect(confirm.pending?.title).toBe('Clear the emergency stop?')
    expect(api.clearEmergencyStop).not.toHaveBeenCalled()

    confirm.cancel()
    await flushPromises()
    expect(api.clearEmergencyStop).not.toHaveBeenCalled()
    expect(wrapper.find('[data-testid="estop-latched"]').exists()).toBe(true)
  })

  it('clears after the operator confirms, and only then', async () => {
    const wrapper = await mountControl(tractorState({ emergency_stop_active: true, authorized: false }))
    vi.mocked(api.clearEmergencyStop).mockResolvedValue({ status: 'ok' } as any)
    vi.mocked(api.getTractorState).mockResolvedValue(tractorState({ emergency_stop_active: false, authorized: false }))

    await wrapper.find('[data-testid="estop-clear"]').trigger('click')
    await flushPromises()
    useConfirmStore().confirm()
    await flushPromises()

    expect(api.clearEmergencyStop).toHaveBeenCalledTimes(1)
    expect(wrapper.find('[data-testid="estop-latched"]').exists()).toBe(false)
  })

  describe('a refused clear tells the operator why, and what to do', () => {
    async function attemptClear(wrapper: Awaited<ReturnType<typeof mountControl>>, error: unknown) {
      vi.mocked(api.clearEmergencyStop).mockRejectedValue(error)
      await wrapper.find('[data-testid="estop-clear"]').trigger('click')
      await flushPromises()
      useConfirmStore().confirm()
      await flushPromises()
      return wrapper.find('[data-testid="estop-clear-problem"]')
    }
    const latched = () => tractorState({ emergency_stop_active: true, authorized: false })

    it('503: the tractor is disabled in config, with the exact backend detail and the way out', async () => {
      const wrapper = await mountControl(latched())
      const detail = 'Tractor platform is disabled in config/tractor.yaml (enabled: false)'
      const box = await attemptClear(wrapper, { response: { status: 503, data: { detail } } })

      expect(box.exists()).toBe(true)
      expect(box.text()).toContain('E-stop not cleared: the tractor is disabled in config.')
      expect(box.text()).toContain('Set enabled: true in config/tractor.yaml and restart the backend')
      expect(box.text()).toContain('The latch is kept across a restart')
      expect(box.text()).toContain(detail)
      // Still latched: the refusal never shows a clear.
      expect(wrapper.find('[data-testid="estop-latched"]').exists()).toBe(true)
    })

    it('409: names each interlock that is still active, in words', async () => {
      const wrapper = await mountControl(latched())
      const detail = 'Cannot clear: interlock still active (tilt_detected, obstacle_detected)'
      const box = await attemptClear(wrapper, { response: { status: 409, data: { detail } } })

      expect(box.text()).toContain('an interlock is still active')
      expect(box.text()).toContain('the tilt limit is exceeded (bring the machine level)')
      expect(box.text()).toContain('an obstacle is detected (move it clear)')
      expect(box.text()).toContain(detail)
    })

    it('409 with a name the UI does not know shows the raw name rather than hiding it', async () => {
      const wrapper = await mountControl(latched())
      const box = await attemptClear(wrapper, {
        response: { status: 409, data: { detail: 'Cannot clear: interlock still active (mystery_interlock)' } },
      })
      expect(box.text()).toContain('Still active: mystery_interlock.')
    })

    it('no answer: says the latch is still set, not that anything was cleared', async () => {
      const wrapper = await mountControl(latched())
      const box = await attemptClear(wrapper, new Error('Network Error'))
      expect(box.text()).toContain('no answer from the mower')
      expect(box.text()).toContain('The latch is still set')
    })

    it('a "rejected" answer shows the backend reason', async () => {
      const wrapper = await mountControl(latched())
      vi.mocked(api.clearEmergencyStop).mockResolvedValue({ status: 'rejected', reason: 'some reason' } as any)
      await wrapper.find('[data-testid="estop-clear"]').trigger('click')
      await flushPromises()
      useConfirmStore().confirm()
      await flushPromises()
      expect(wrapper.find('[data-testid="estop-clear-problem"]').text()).toContain('some reason')
    })

    it('is an alert that stays on screen (not a toast) until dismissed', async () => {
      const wrapper = await mountControl(latched())
      const box = await attemptClear(wrapper, { response: { status: 503, data: { detail: 'disabled' } } })
      expect(wrapper.find('[data-testid="estop-latched"]').attributes('role')).toBe('alert')
      expect(box.exists()).toBe(true)

      await new Promise((r) => setTimeout(r, 50))
      expect(wrapper.find('[data-testid="estop-clear-problem"]').exists()).toBe(true)

      await wrapper.find('[data-testid="estop-clear-dismiss"]').trigger('click')
      expect(wrapper.find('[data-testid="estop-clear-problem"]').exists()).toBe(false)
    })

    it('is cleared by the next attempt', async () => {
      const wrapper = await mountControl(latched())
      await attemptClear(wrapper, { response: { status: 409, data: { detail: 'Cannot clear: interlock still active (tilt_detected)' } } })

      vi.mocked(api.clearEmergencyStop).mockResolvedValue({ status: 'ok' } as any)
      vi.mocked(api.getTractorState).mockResolvedValue(tractorState({ emergency_stop_active: false, authorized: false }))
      await wrapper.find('[data-testid="estop-clear"]').trigger('click')
      await flushPromises()
      useConfirmStore().confirm()
      await flushPromises()

      expect(wrapper.find('[data-testid="estop-clear-problem"]').exists()).toBe(false)
      expect(wrapper.find('[data-testid="estop-latched"]').exists()).toBe(false)
    })
  })

  it('latched but not fully confirmed: the backend\'s 500 detail is shown, never plain "latched"', async () => {
    const wrapper = await mountControl()
    const detail = 'Emergency stop latched, but not confirmed for: blade_pto. Treat the mower as still live and stop it at the machine.'
    vi.mocked(api.emergencyStop).mockRejectedValue({ response: { status: 500, data: { detail } } })
    vi.mocked(api.getTractorState).mockResolvedValue(tractorState({ emergency_stop_active: true, authorized: false }))

    await button(wrapper).trigger('click')
    await flushPromises()

    expect(wrapper.find('[data-testid="estop-latched"]').exists()).toBe(true)
    const partial = wrapper.find('[data-testid="estop-partial"]')
    expect(partial.exists()).toBe(true)
    expect(partial.text()).toContain('Stop not fully confirmed')
    expect(partial.text()).toContain('not confirmed for: blade_pto')
  })
})
