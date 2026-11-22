// The power store: INA3221 channels over REST, validated, with a reference-
// counted poll and an age that keeps counting while nothing new arrives.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { usePowerStore } from '@/stores/power'
import { POWER_STALE_S, powerChannelView } from '@/utils/controllerView'
import * as api from '@/services/api'
import { patched, powerExamples } from './helpers/controllersFixtures'

describe('power store', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-11-22T12:00:00Z'))
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })
  afterEach(() => vi.useRealTimers())

  it('reads the document’s simulation example; channel 3 is the battery', async () => {
    const [sim] = powerExamples()
    vi.mocked(api.getPowerChannels).mockResolvedValue(sim)
    const store = usePowerStore()
    expect(await store.refresh()).toBe(true)
    expect(store.battery).toMatchObject({ channel: 3, role: 'battery', state: 'simulated', voltage_v: 12.6 })
    expect(store.data?.channels.map((c) => c.state)).toEqual(['unused', 'unused', 'simulated'])
  })

  it('the "sensor manager not started" example is unavailable with its reason, not zeros', async () => {
    const [, down] = powerExamples()
    vi.mocked(api.getPowerChannels).mockResolvedValue(down)
    const store = usePowerStore()
    await store.refresh()
    expect(store.battery).toMatchObject({ state: 'unavailable', voltage_v: null, detail: 'The sensor manager has not been started.' })
  })

  it('an empty object or a failed request is an error with the last good reading kept', async () => {
    const [sim] = powerExamples()
    const store = usePowerStore()
    vi.mocked(api.getPowerChannels).mockResolvedValue(sim)
    await store.refresh()
    vi.mocked(api.getPowerChannels).mockResolvedValue({})
    expect(await store.refresh()).toBe(false)
    expect(store.error?.kind).toBe('bad-response')
    vi.mocked(api.getPowerChannels).mockRejectedValue(new Error('Network Error'))
    expect(await store.refresh()).toBe(false)
    expect(store.error?.kind).toBe('request-failed')
    expect(store.battery?.voltage_v).toBe(12.6)
  })

  it('polls while watched, stops with the last watcher, and counts watchers', async () => {
    const [sim] = powerExamples()
    vi.mocked(api.getPowerChannels).mockResolvedValue(sim)
    const store = usePowerStore()
    const stopA = store.watch()
    const stopB = store.watch()
    await vi.advanceTimersByTimeAsync(4100)
    const calls = vi.mocked(api.getPowerChannels).mock.calls.length
    expect(calls).toBeGreaterThanOrEqual(3) // first read + two polls
    stopA()
    stopA() // idempotent
    await vi.advanceTimersByTimeAsync(2100)
    expect(vi.mocked(api.getPowerChannels).mock.calls.length).toBeGreaterThan(calls)
    stopB()
    const after = vi.mocked(api.getPowerChannels).mock.calls.length
    await vi.advanceTimersByTimeAsync(10_000)
    expect(vi.mocked(api.getPowerChannels).mock.calls.length).toBe(after)
  })

  describe('reading state', () => {
    const [sim] = powerExamples()
    const battery = sim.channels[2]

    it('a held reading turns stale: the report age plus the time since it was received', () => {
      const live = patched(battery, { state: 'real', age_s: 0.2 })
      expect(powerChannelView(live, 0, false)).toMatchObject({ tone: 'ok', text: 'Live', stale: false })
      expect(powerChannelView(live, POWER_STALE_S, false)).toMatchObject({ tone: 'warn', text: 'Stale', stale: true })
      expect(powerChannelView(patched(live, { age_s: 9 }), 0, false)).toMatchObject({ stale: true })
    })

    it('simulated is never drawn as real, and unavailable and unused are their own states', () => {
      expect(powerChannelView(battery, 0, true)).toMatchObject({ tone: 'sim' })
      expect(powerChannelView(patched(battery, { state: 'real' }), 0, true)).toMatchObject({ tone: 'sim' })
      expect(powerChannelView(patched(battery, { state: 'unavailable', age_s: null }), 0, false)).toMatchObject({ tone: 'unknown', text: 'Unavailable' })
      expect(powerChannelView(sim.channels[0], 0, true)).toMatchObject({ tone: 'unknown', text: 'Not wired', ageS: null })
    })
  })
})
