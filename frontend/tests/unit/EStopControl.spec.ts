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
})
