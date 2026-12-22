// The "Own base station" card of the RTK diagnostics panel: what GET /api/v2/rtk/base says about
// the project's own base, and what it cannot say. The report's shape is the route's own
// (backend/src/api/routers/rtk_base.py).
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import RtkBaseCard from '@/components/RtkBaseCard.vue'
import RtkDiagnosticsPanel from '@/components/RtkDiagnosticsPanel.vue'
import apiClient from '@/services/api'

const get = apiClient.get as unknown as Mock
const BASE_ROUTE = '/api/v2/rtk/base'

let wrapper: VueWrapper | null = null
// Braces: a beforeEach that returns the mock would have vitest call it again as a cleanup hook.
beforeEach(() => {
  get.mockReset()
})
afterEach(() => {
  wrapper?.unmount()
  wrapper = null
  vi.useRealTimers()
})

const err = (status: number, detail?: string) => ({ response: { status, data: detail ? { detail } : {}, headers: {} } })

// What the Orange Pi's receiver sends: the station position and MSM7 for five constellations.
const MSM7 = [1077, 1087, 1097, 1117, 1127]
const report = (over: Record<string, unknown> = {}) => ({
  data: {
    configured: true,
    address: '192.168.1.61',
    port: 5017,
    reachable: true,
    rtcm_age_s: 0,
    message_types: [1005, ...MSM7],
    ...over,
  },
})
const UNCONFIGURED = {
  data: { configured: false, address: null, port: null, reachable: false, rtcm_age_s: null, message_types: [] },
}

async function mountCard(props: Record<string, unknown> = {}) {
  wrapper = mount(RtkBaseCard, { props })
  await flushPromises()
  return wrapper
}
const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()
const has = (id: string) => wrapper!.find(`[data-testid="${id}"]`).exists()
const noPlaceholders = () => expect(wrapper!.text()).not.toMatch(/undefined|null|NaN/)

describe('RtkBaseCard: what the report says', () => {
  it('reads the base route, and says what no own base means instead of showing an empty one', async () => {
    get.mockResolvedValue(UNCONFIGURED)
    await mountCard()
    expect(get).toHaveBeenCalledTimes(1)
    expect(get).toHaveBeenCalledWith(BASE_ROUTE)
    expect(text('rtk-base-unconfigured')).toContain('RTK_BASE_ADDR')
    expect(text('rtk-base-unconfigured')).toContain('NTRIP caster')
    for (const id of ['rtk-base-address', 'rtk-base-stream', 'rtk-base-messages']) expect(has(id)).toBe(false)
    noPlaceholders()
  })

  it('a base that answers: its address, the stream, and the constellations its messages name', async () => {
    get.mockResolvedValue(report())
    await mountCard()
    expect(text('rtk-base-address')).toBe('192.168.1.61:5017')
    expect(text('rtk-base-stream')).toBe('answers')
    expect(text('rtk-base-age')).toBe('0.0 s')
    expect(text('rtk-base-messages')).toBe('1005, 1077, 1087, 1097, 1117, 1127')
    expect(text('rtk-base-systems')).toBe('GPS MSM7, GLONASS MSM7, Galileo MSM7, QZSS MSM7, BeiDou MSM7')
    expect(has('rtk-base-no-position')).toBe(false)
    expect(has('rtk-base-no-observations')).toBe(false)
    noPlaceholders()
  })

  it('never calls a stream good on frames alone: a valid frame does not show that a satellite is in it', async () => {
    get.mockResolvedValue(report())
    await mountCard()
    expect(text('rtk-base-caution')).toContain('does not show that any observation message holds a satellite')
    expect(wrapper!.text()).not.toMatch(/healthy|good|ready/i)
  })

  it('no observation message the rover accepts is a warning, and MSM4 is enough to clear it', async () => {
    get.mockResolvedValue(report({ message_types: [1005, 1071, 1072, 1076] })) // GPS MSM1, MSM2, MSM6
    await mountCard()
    expect(text('rtk-base-no-observations')).toContain('cannot get an RTK fix')
    expect(text('rtk-base-systems')).toBe('none')

    get.mockResolvedValue(report({ message_types: [1005, 1074] })) // GPS MSM4
    await wrapper!.setProps({ refreshKey: 1 })
    await flushPromises()
    expect(has('rtk-base-no-observations')).toBe(false)
    expect(text('rtk-base-systems')).toBe('GPS MSM4')
  })

  it('no station position message is a warning', async () => {
    get.mockResolvedValue(report({ message_types: MSM7 }))
    await mountCard()
    expect(text('rtk-base-no-position')).toContain('1005 or 1006')
    get.mockResolvedValue(report({ message_types: [1006, ...MSM7] }))
    await wrapper!.setProps({ refreshKey: 1 })
    await flushPromises()
    expect(has('rtk-base-no-position')).toBe(false)
  })

  it('a base that does not answer says so and shows no message list', async () => {
    get.mockResolvedValue(report({ reachable: false, rtcm_age_s: null, message_types: [] }))
    await mountCard()
    expect(text('rtk-base-stream')).toBe('NOT answering')
    expect(text('rtk-base-age')).toBe('no frame')
    expect(text('rtk-base-silent')).toContain('valid checksum')
    for (const id of ['rtk-base-messages', 'rtk-base-systems', 'rtk-base-caution']) expect(has(id)).toBe(false)
    noPlaceholders()
  })

  it('fields the route left out read "not reported", never undefined', async () => {
    get.mockResolvedValue(report({ address: null, port: null, rtcm_age_s: null }))
    await mountCard()
    expect(text('rtk-base-address')).toBe('not reported')
    expect(text('rtk-base-age')).toBe('no frame')
    noPlaceholders()
  })
})

describe('RtkBaseCard: when it cannot read', () => {
  it('a failed read is a visible error with Retry, and a good read clears it', async () => {
    get.mockRejectedValue(err(503, 'probe failed'))
    await mountCard()
    expect(wrapper!.get('[data-testid="rtk-base-error"]').attributes('role')).toBe('alert')
    expect(text('rtk-base-error')).toContain('probe failed')
    expect(text('rtk-base-error')).toContain('Nothing is shown as fine')
    expect(has('rtk-base-stream')).toBe(false)

    get.mockResolvedValue(report())
    await wrapper!.get('[data-testid="rtk-base-retry"]').trigger('click')
    await flushPromises()
    expect(has('rtk-base-error')).toBe(false)
    expect(text('rtk-base-stream')).toBe('answers')
  })

  it('no answer at all says the state is not confirmed', async () => {
    get.mockRejectedValue(new Error('Network Error'))
    await mountCard()
    expect(text('rtk-base-error')).toContain('no answer from the mower')
  })

  it('a failure after a good read keeps the last values, marked stale, with their age', async () => {
    get.mockResolvedValue(report())
    await mountCard()
    get.mockRejectedValue(err(503, 'probe failed'))
    await wrapper!.setProps({ refreshKey: 1 })
    await flushPromises()
    expect(text('rtk-base-error')).toContain('last read')
    expect(text('rtk-base-address')).toBe('192.168.1.61:5017')
    expect(wrapper!.get('[data-testid="rtk-base-card"]').classes()).toContain('card--stale')
  })

  it.each([{}, { configured: 'yes', message_types: [] }, { configured: true, message_types: 'none' }])(
    'an answer that is not a base report is not shown as one: %j',
    async (data) => {
      get.mockResolvedValue({ data })
      await mountCard()
      expect(text('rtk-base-error')).toContain('not with a base station report')
      expect(has('rtk-base-stream')).toBe(false)
    },
  )

  it('says it is reading until the first answer arrives', async () => {
    get.mockReturnValue(new Promise(() => {}))
    await mountCard()
    expect(text('rtk-base-loading')).toContain('Reading the base station')
    expect(wrapper!.get('[data-testid="rtk-base-loading"]').attributes('role')).toBe('status')
  })

  it('reading goes stale when answers stop coming and the old numbers say how old they are', async () => {
    vi.useFakeTimers()
    get.mockResolvedValue(report())
    wrapper = mount(RtkBaseCard, { props: { autoRefresh: false } })
    await flushPromises()
    expect(has('rtk-base-stale')).toBe(false)
    await vi.advanceTimersByTimeAsync(16_000)
    expect(text('rtk-base-stale')).toContain('No update for 16 s')
    expect(wrapper!.get('[data-testid="rtk-base-card"]').classes()).toContain('card--stale')
  })
})

describe('RtkBaseCard: when it asks', () => {
  it('every 5 s while auto-refresh is on, and not at all once it is off', async () => {
    vi.useFakeTimers()
    get.mockResolvedValue(report())
    wrapper = mount(RtkBaseCard, { props: { autoRefresh: true } })
    await flushPromises()
    expect(get).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(5000)
    expect(get).toHaveBeenCalledTimes(2)
    await wrapper.setProps({ autoRefresh: false })
    await vi.advanceTimersByTimeAsync(20_000)
    expect(get).toHaveBeenCalledTimes(2)
  })

  it('on demand when the panel says refresh', async () => {
    get.mockResolvedValue(report())
    await mountCard()
    await wrapper!.setProps({ refreshKey: 1 })
    await flushPromises()
    expect(get).toHaveBeenCalledTimes(2)
  })

  it('one read at a time: a refresh while one is still out asks nothing more', async () => {
    // The executor form: CI runs vitest on Node 20, which has no Promise.withResolvers.
    let answer: (value: unknown) => void = () => {}
    get.mockReturnValue(new Promise((resolve) => (answer = resolve)))
    await mountCard()
    await wrapper!.setProps({ refreshKey: 1 })
    await wrapper!.setProps({ refreshKey: 2 })
    expect(get).toHaveBeenCalledTimes(1)
    answer(report())
    await flushPromises()
    expect(text('rtk-base-stream')).toBe('answers')
  })

  it('stops its timers when it goes away', async () => {
    vi.useFakeTimers()
    get.mockResolvedValue(report())
    await mountCard()
    wrapper!.unmount()
    wrapper = null
    await vi.advanceTimersByTimeAsync(30_000)
    expect(get).toHaveBeenCalledTimes(1)
  })
})

describe('RtkBaseCard in the RTK diagnostics panel', () => {
  const diagnostics = {
    data: {
      ntrip: { enabled: false },
      gps: { mode: 'rtk', reading: null, last_hdop: 0.9, rtk_status: 'RTK_FIXED', satellites: 14, nmea: null },
      hardware: { gps_type: 'LC29H-DA' },
    },
  }

  it('sits beside the other cards, and the panel Refresh asks the base route again', async () => {
    get.mockImplementation(async (url: string) => (url === BASE_ROUTE ? report() : diagnostics))
    wrapper = mount(RtkDiagnosticsPanel)
    await flushPromises()
    expect(text('rtk-base-address')).toBe('192.168.1.61:5017')
    const before = get.mock.calls.filter(([url]) => url === BASE_ROUTE).length
    await wrapper.findAll('button').find((b) => b.text() === 'Refresh')!.trigger('click')
    await flushPromises()
    expect(get.mock.calls.filter(([url]) => url === BASE_ROUTE).length).toBe(before + 1)
  })

  it('a base that cannot be read does not hide the diagnostics, and the other way round', async () => {
    get.mockImplementation(async (url: string) => {
      if (url === BASE_ROUTE) throw err(503, 'probe failed')
      return diagnostics
    })
    wrapper = mount(RtkDiagnosticsPanel)
    await flushPromises()
    expect(has('rtk-base-error')).toBe(true)
    expect(has('rtk-error')).toBe(false)
    expect(wrapper.text()).toContain('RTK_FIXED')

    get.mockImplementation(async (url: string) => {
      if (url === BASE_ROUTE) return report()
      throw err(503, 'gps service down')
    })
    await wrapper.findAll('button').find((b) => b.text() === 'Refresh')!.trigger('click')
    await flushPromises()
    expect(text('rtk-error')).toContain('gps service down')
    expect(has('rtk-base-error')).toBe(false)
    expect(text('rtk-base-stream')).toBe('answers')
  })
})
