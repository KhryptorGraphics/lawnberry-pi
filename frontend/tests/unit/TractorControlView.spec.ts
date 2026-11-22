// Model: ControlView.unlock.spec.ts. Exercises TractorControlView.vue wired to
// the real (Pinia-backed) tractor store and toast store, with only the network
// boundary (services/api, services/websocket) mocked — see vitest.setup.ts.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'
import TractorControlView from '@/views/TractorControlView.vue'
import { useToastStore } from '@/stores/toast'
import apiClient from '@/services/api'
import * as api from '@/services/api'

function getTractorWsEntry() {
  const instances = (globalThis as any).__wsMockInstances as Array<{
    type: string
    instance: any
    topicCallbacks: any
  }>
  for (let i = instances.length - 1; i >= 0; i -= 1) {
    if (instances[i].type === 'telemetry') return instances[i]
  }
  throw new Error('Tractor WebSocket mock was not initialized')
}

function baseState(overrides: Record<string, any> = {}) {
  return {
    left_lever: 0,
    right_lever: 0,
    throttle: 0,
    blade_engaged: false,
    engine: 'off',
    enabled: true,
    emergency_stop_active: false,
    authorized: false,
    interlock_reason: null,
    last_updated: new Date(2026, 0, 1, 12, 0, 0).toISOString(),
    engine_running: false,
    moving: false,
    reversing: false,
    ...overrides,
  }
}

async function mountView(initialState = baseState()) {
  vi.mocked(api.getTractorState).mockResolvedValue(initialState)
  apiClient.get.mockImplementation((url: string) => {
    if (url.startsWith('/api/v2/camera')) {
      return Promise.resolve({ data: {} })
    }
    return Promise.resolve({ data: {} })
  })
  apiClient.post.mockResolvedValue({ data: {} })

  const wrapper = mount(TractorControlView)
  await flushPromises()
  return wrapper
}

describe('TractorControlView', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  afterEach(() => {
    const instances = (globalThis as any).__wsMockInstances as Array<any>
    if (instances) instances.length = 0
  })

  it('fetches state once on mount and syncs the drivetrain sliders', async () => {
    const wrapper = await mountView(baseState({ left_lever: 0.4, right_lever: -0.6, throttle: 0.6 }))

    expect(api.getTractorState).toHaveBeenCalledTimes(1)
    const leftInput = wrapper.find('[data-testid="left-lever-slider"]')
    const rightInput = wrapper.find('[data-testid="right-lever-slider"]')
    expect(Number((leftInput.element as HTMLInputElement).value)).toBeCloseTo(0.4)
    expect(Number((rightInput.element as HTMLInputElement).value)).toBeCloseTo(-0.6)
  })

  it('toggles authorize/revoke based on current state', async () => {
    const wrapper = await mountView(baseState({ authorized: false }))
    vi.mocked(api.tractorAuthorize).mockResolvedValue({ status: 'authorized' } as any)

    const authorizeButton = wrapper.findAll('button').find((b) => b.text() === 'Authorize')!
    await authorizeButton.trigger('click')
    await flushPromises()

    expect(api.tractorAuthorize).toHaveBeenCalledWith(true)
  })

  it('emergency stop instantly reflects emergency_stop_active through the real store', async () => {
    const wrapper = await mountView(baseState({ authorized: true }))
    vi.mocked(api.emergencyStop).mockResolvedValue({ status: 'emergency_stop', engine: 'running' } as any)
    vi.mocked(api.getTractorState).mockResolvedValue(
      baseState({ emergency_stop_active: true, authorized: false })
    )

    const estopButton = wrapper.findAll('button').find((b) => b.text().includes('EMERGENCY STOP'))!
    await estopButton.trigger('click')
    await flushPromises()

    expect(wrapper.text()).toContain('E-STOP')
  })

  it('surfaces a toast (does not throw) when an actuator command is rejected', async () => {
    const wrapper = await mountView(baseState({ left_lever: 0, authorized: true }))
    vi.mocked(api.tractorLeftLever).mockResolvedValue({
      status: 'rejected',
      reason: 'emergency stop active',
    } as any)

    const leftInput = wrapper.find('[data-testid="left-lever-slider"]')
    await leftInput.setValue(0.5)
    await leftInput.trigger('change')
    await flushPromises()

    const toastStore = useToastStore()
    expect(toastStore.toasts.some((t) => t.message.includes('emergency stop active'))).toBe(true)
  })

  it('updates the GPS display from a telemetry.navigation WS tick', async () => {
    const wrapper = await mountView()
    const wsEntry = getTractorWsEntry()
    const callbacks = wsEntry.topicCallbacks.get('telemetry.navigation') as
      | Array<{ callback: (data: any) => void }>
      | undefined
    expect(callbacks?.length ?? 0).toBeGreaterThan(0)

    callbacks!.forEach((entry) =>
      entry.callback({ position: { latitude: 40.123456, longitude: -74.654321, satellites: 9 } })
    )
    await flushPromises()

    expect(wrapper.text()).toContain('40.123456')
  })

  describe('slider gating and server follow (F1 quick fixes)', () => {
    const sliders = ['left-lever-slider', 'right-lever-slider', 'throttle-slider']
    const disabledStates = (wrapper: any) =>
      sliders.map((id) => (wrapper.find(`[data-testid="${id}"]`).element as HTMLInputElement).disabled)

    it('disables every slider while the operator is not authorised', async () => {
      const wrapper = await mountView(baseState({ authorized: false }))
      expect(disabledStates(wrapper)).toEqual([true, true, true])
    })

    it('disables every slider while the E-stop is latched, even if authorised', async () => {
      const wrapper = await mountView(baseState({ authorized: true, emergency_stop_active: true }))
      expect(disabledStates(wrapper)).toEqual([true, true, true])
    })

    it('enables the sliders when authorised and the E-stop is clear', async () => {
      const wrapper = await mountView(baseState({ authorized: true }))
      expect(disabledStates(wrapper)).toEqual([false, false, false])
    })

    it('gives each slider an accessible name through its label', async () => {
      const wrapper = await mountView(baseState({ authorized: true }))
      for (const id of sliders) {
        const input = wrapper.find(`[data-testid="${id}"]`)
        const label = wrapper.find(`label[for="${input.attributes('id')}"]`)
        expect(label.exists()).toBe(true)
        expect(label.text().length).toBeGreaterThan(0)
        expect(input.attributes('aria-valuetext')).toBeTruthy()
      }
    })

    it('follows server state after mount, from a telemetry.tractor tick', async () => {
      const wrapper = await mountView(baseState({ authorized: true, left_lever: 0 }))
      const callbacks = getTractorWsEntryFor('telemetry.tractor')
      callbacks.forEach((entry) =>
        entry.callback({
          tractor: baseState({
            authorized: true,
            left_lever: 0.75,
            last_updated: new Date(2026, 0, 1, 12, 0, 5).toISOString(),
          }),
          source: 'hardware',
        })
      )
      await flushPromises()

      const left = wrapper.find('[data-testid="left-lever-slider"]').element as HTMLInputElement
      expect(Number(left.value)).toBeCloseTo(0.75)
    })

    it('keeps the E-stop button enabled while another command is in flight', async () => {
      const wrapper = await mountView(baseState({ authorized: true }))
      vi.mocked(api.tractorLeftLever).mockReturnValue(new Promise(() => undefined) as any)
      const leftInput = wrapper.find('[data-testid="left-lever-slider"]')
      await leftInput.setValue(0.5)
      await leftInput.trigger('change')

      const estop = wrapper.find('button[aria-label="Emergency stop"]')
      expect((estop.element as HTMLButtonElement).disabled).toBe(false)
    })
  })
})

// Every mocked useWebSocket() handle that has a listener on `topic` (the store
// and the view each hold their own handle on the shared connection).
function getTractorWsEntryFor(topic: string): Array<{ callback: (data: any) => void }> {
  const instances = (globalThis as any).__wsMockInstances as Array<{ topicCallbacks: Map<string, any[]> }>
  return instances.flatMap((entry) => entry.topicCallbacks.get(topic) ?? [])
}
