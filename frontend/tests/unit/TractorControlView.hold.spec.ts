// Hold to run on the Manual Control page (F06, SF-08). The mower keeps a lever or the
// throttle in force only for its hold (`duration_ms`); the page re-sends a slider the operator
// still holds well inside that hold and nothing once it is let go, so the mower's command
// deadman returns it to neutral / idle when the operator, the tab or the link goes away.
// Only the network boundary (services/api, services/websocket) is mocked.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import TractorControlView from '@/views/TractorControlView.vue'
import apiClient from '@/services/api'
import * as api from '@/services/api'
import { useConfirmStore } from '@/stores/confirm'
import type { TractorState } from '@/types/control'
import { HOLD_MS, RESEND_MS } from '@/composables/useCommandSender'
import { makeTractorState } from './helpers/tractorFixtures'

let wrapper: VueWrapper | null = null

async function mountView(overrides: Partial<TractorState> = {}) {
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

async function drag(id: string, value: number) {
  const el = byId(id)
  ;(el.element as HTMLInputElement).value = String(value)
  await el.trigger('input')
}

function calls(fn: unknown): unknown[][] {
  return vi.mocked(fn as (...a: unknown[]) => unknown).mock.calls
}

describe('TractorControlView hold to run', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    localStorage.clear()
    vi.mocked(api.tractorLeftLever).mockResolvedValue({ status: 'ok' })
    vi.mocked(api.tractorRightLever).mockResolvedValue({ status: 'ok' })
    vi.mocked(api.tractorThrottle).mockResolvedValue({ status: 'ok' })
  })
  // Every timer of the page is fake from before it mounts: a re-send happens only when a test
  // advances time (flushPromises uses setImmediate, which is not faked).
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] })
  })
  afterEach(async () => {
    wrapper?.unmount()
    wrapper = null
    // A held lever is neutralised on unmount and a failed neutral is retried after the page is
    // gone; settle that on this test's fake clock and drop it, so it never reaches the next test.
    await flushPromises()
    vi.clearAllTimers()
    // vitest.setup.ts keeps every WebSocket mock it made here; start each test empty.
    const mocks = globalThis as unknown as { __wsMockInstances?: unknown[] }
    if (mocks.__wsMockInstances) mocks.__wsMockInstances.length = 0
    vi.useRealTimers()
  })

  it('re-sends a held lever inside its hold for as long as it is held', async () => {
    await mountView({ authorized: true })

    await drag('left-lever-slider', 0.6)
    await vi.advanceTimersByTimeAsync(3 * HOLD_MS)

    const sent = calls(api.tractorLeftLever)
    expect(sent.length).toBeGreaterThanOrEqual((3 * HOLD_MS) / RESEND_MS - 1)
    for (const args of sent) expect(args).toEqual([0.6, HOLD_MS])
  })

  it('keeps both levers and the throttle refreshed together', async () => {
    await mountView({ authorized: true, engine: 'running' })
    const at: Record<string, number[]> = { left: [], right: [], throttle: [] }
    vi.mocked(api.tractorLeftLever).mockImplementation(async () => (at.left.push(Date.now()), { status: 'ok' }))
    vi.mocked(api.tractorRightLever).mockImplementation(async () => (at.right.push(Date.now()), { status: 'ok' }))
    vi.mocked(api.tractorThrottle).mockImplementation(async () => (at.throttle.push(Date.now()), { status: 'ok' }))

    await drag('left-lever-slider', 0.5)
    await drag('right-lever-slider', 0.5)
    await drag('throttle-slider', 0.5)
    await vi.advanceTimersByTimeAsync(5 * HOLD_MS)

    for (const ch of ['left', 'right', 'throttle']) {
      const gaps = at[ch].slice(1).map((t, i) => t - at[ch][i])
      expect(at[ch].length, ch).toBeGreaterThan(5)
      expect(Math.max(...gaps), ch).toBeLessThan(HOLD_MS) // never lapses while held
    }
  })

  it('stops re-sending the moment the slider is let go (spring off): the mower times it out', async () => {
    await mountView({ authorized: true })
    await byId('spring-toggle').setValue(false)

    await drag('left-lever-slider', 0.6)
    await vi.advanceTimersByTimeAsync(RESEND_MS + 50)
    await byId('left-lever-slider').trigger('blur') // release
    const count = calls(api.tractorLeftLever).length
    await vi.advanceTimersByTimeAsync(3 * HOLD_MS)

    expect(calls(api.tractorLeftLever).length).toBe(count)
  })

  it('stops re-sending a lever the mower refused', async () => {
    await mountView({ authorized: true })
    vi.mocked(api.tractorLeftLever).mockResolvedValue({
      status: 'rejected',
      reason: 'emergency stop active',
    })

    await drag('left-lever-slider', 0.6)
    await vi.advanceTimersByTimeAsync(3 * HOLD_MS)

    expect(calls(api.tractorLeftLever).length).toBe(1)
  })

  // The mower switches a hand-engaged blade off once nothing comes from its operator for one hold.
  describe('blade engaged on this page', () => {
    const STILL_HERE = 4711
    let mower: Partial<TractorState>
    const live = { authorized: true, engine: 'running', engine_running: true } as const

    /** The mower's 5 Hz reports for `ms`. */
    async function reports(ms: number) {
      const instances = (globalThis as any).__wsMockInstances as Array<{ topicCallbacks: Map<string, any[]> }>
      for (let t = 0; t < ms; t += 200) {
        await vi.advanceTimersByTimeAsync(200)
        const tractor = makeTractorState({ ...mower, last_updated: new Date().toISOString() })
        instances.forEach((e) => e.topicCallbacks.get('telemetry.tractor')?.forEach((c) => c.callback({ tractor })))
        await flushPromises()
      }
    }
    const stillHere = () => calls(api.tractorBlade).filter((args) => args.length === 2)

    async function engage() {
      mower = { ...live }
      await mountView(mower)
      vi.mocked(api.tractorBlade).mockResolvedValue({ status: 'ok', blade_engaged: true, engagement: STILL_HERE })
      await byId('blade-toggle').trigger('click')
      await flushPromises()
      useConfirmStore().confirm()
      await flushPromises()
      mower = { ...live, blade_engaged: true }
    }
    afterEach(() => {
      vi.restoreAllMocks()
    })

    it('says "still here" well inside the hold while the mower reports', async () => {
      await engage()
      await reports(3 * HOLD_MS)
      expect(stillHere().length).toBeGreaterThanOrEqual(8)
      for (const args of stillHere()) expect(args).toEqual([true, STILL_HERE])
    })

    it('says nothing without reports from the mower: time alone is not a connection', async () => {
      await engage()
      await vi.advanceTimersByTimeAsync(5 * HOLD_MS)
      expect(stillHere()).toEqual([])
    })

    it('says nothing while the page is hidden', async () => {
      await engage()
      vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden')
      await reports(2 * HOLD_MS)
      expect(stillHere()).toEqual([])
    })

    it('stops for good once the mower says the engagement is over', async () => {
      await engage()
      vi.mocked(api.tractorBlade).mockResolvedValue({ status: 'rejected', reason: 'this blade engagement is over' })
      await reports(3 * HOLD_MS)
      expect(stillHere().length).toBe(1)
    })

    it('never keeps a blade on that it did not engage (a reload, another page, a mission)', async () => {
      mower = { ...live, blade_engaged: true }
      await mountView(mower)
      await reports(2 * HOLD_MS)
      expect(calls(api.tractorBlade)).toEqual([])
    })

    it('says why the mower switched the blade off, and does not engage it again', async () => {
      await engage()
      mower = { ...live, blade_dropped_reason: 'no command from the operator for 2.0 s' }
      await reports(2 * HOLD_MS)
      expect(byId('banner-blade-dropped').text()).toContain('no command from the operator for 2.0 s')
      expect(byId('fact-blade').text()).toBe('off')
      expect(calls(api.tractorBlade).length).toBe(1) // the click
    })
  })

  it('tells the operator the controls are hold to run', async () => {
    await mountView({ authorized: true })
    expect(wrapper!.text()).toContain('Hold to run')
    expect(wrapper!.text()).toContain(`within ${(HOLD_MS / 1000).toFixed(0)} s`)
  })
})
