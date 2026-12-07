// The IMU source card on /telemetry (GET /api/v2/sensors/imu/status, IMUSummary): where the IMU is
// read, said only as far as the answer proves it, with the driver's own age and reason; a
// simulated sensor is never drawn as real, and an older backend (no source, a constant 0.0 age) is
// "Not reported" without an age.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import ImuSourceCard from '@/components/ImuSourceCard.vue'
import apiClient from '@/services/api'

const URL = '/api/v2/sensors/imu/status'
// sensors.py IMUSummary with bno085_driver.status(), transport remote-udp (2026-12-07).
const STREAM = { accepted: 18342, rejected: 2, boot_id: 305419896, seq: 18342, yaw_epoch: 0, peer: '10.73.56.2' }
const ALTA = {
  initialized: true,
  running: true,
  last_read_age_s: 0.04,
  last_reading: { roll: 1.2, pitch: -0.4 },
  source: 'real',
  detail: null,
  stream: STREAM,
}
const LOST = {
  ...ALTA,
  last_read_age_s: 12.4,
  last_reading: null,
  source: 'unavailable',
  detail: 'last sample is 12.40 s old (stale after 0.2 s)',
}
// A backend before the honest status: three constants, no source.
const OLD = { initialized: true, running: true, last_read_age_s: 0.0, last_reading: null }

let wrapper: VueWrapper | null = null
const get = apiClient.get as unknown as { mockImplementation: (fn: (url: string) => unknown) => void }

function answer(body: unknown) {
  get.mockImplementation(async (url: string) => {
    if (url !== URL) throw new Error(`unexpected ${url}`)
    if (body && typeof body === 'object' && 'response' in body) throw body
    return { data: body }
  })
}
async function mountCard() {
  wrapper = mount(ImuSourceCard)
  await flushPromises()
  return wrapper
}
const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()
const has = (id: string) => wrapper!.find(`[data-testid="${id}"]`).exists()

describe('IMU source card', () => {
  beforeEach(() => answer(ALTA))
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
  })

  it('the Alta stream, frames arriving: real, where it is read, the frame age in ms and the counters', async () => {
    await mountCard()
    expect(text('imu-source-badge')).toContain('Real')
    expect(wrapper!.get('[data-testid="imu-source-badge"]').attributes('data-tone')).toBe('ok')
    expect(text('imu-where')).toBe('Sense HAT on the Alta, over Ethernet')
    expect(text('imu-age')).toBe('40 ms old')
    expect(text('imu-stream')).toBe('from 10.73.56.2: 18342 frames accepted, 2 rejected')
    expect(has('imu-detail')).toBe(false)
  })

  it('the stream stopped: no reading with the driver’s own reason and the age it reached, never real', async () => {
    answer(LOST)
    await mountCard()
    expect(text('imu-source-badge')).toContain('No reading')
    expect(wrapper!.get('[data-testid="imu-source-badge"]').attributes('data-tone')).toBe('fault')
    expect(text('imu-where')).toBe('Sense HAT on the Alta, over Ethernet')
    expect(text('imu-age')).toBe('12 s old')
    expect(text('imu-detail')).toBe('last sample is 12.40 s old (stale after 0.2 s)')
    expect(wrapper!.text()).not.toContain('Real')
  })

  it('simulated: marked as simulated, with no age (the backend’s 0.0 is not one)', async () => {
    answer({ ...OLD, source: 'simulated', detail: 'simulated orientation', stream: null })
    await mountCard()
    expect(text('imu-source-badge')).toContain('Simulated')
    expect(wrapper!.get('[data-testid="imu-source-badge"]').attributes('data-tone')).toBe('sim')
    expect(text('imu-where')).toBe('Simulated: no sensor is being read')
    expect(has('imu-age')).toBe(false)
  })

  it('a real sample with no stream block is read here; an unavailable one without it is not known', async () => {
    answer({ ...ALTA, stream: null, last_read_age_s: 0.12 })
    await mountCard()
    expect(text('imu-where')).toBe('Read on this computer, not streamed from the Alta')
    expect(text('imu-age')).toBe('120 ms old')
    expect(has('imu-stream')).toBe(false)
    wrapper!.unmount()

    answer({ ...OLD, source: 'unavailable', detail: 'imu.peer_address is not set', stream: null, last_read_age_s: null })
    await mountCard()
    expect(text('imu-where')).toBe('Not known: nothing is reading it')
    expect(text('imu-age')).toBe('None yet')
    expect(text('imu-detail')).toBe('imu.peer_address is not set')
  })

  it('a backend that does not report the source: Not reported, and the constant 0.0 is not shown as an age', async () => {
    answer(OLD)
    await mountCard()
    expect(text('imu-source-badge')).toContain('Not reported')
    expect(wrapper!.get('[data-testid="imu-source-badge"]').attributes('data-tone')).toBe('unknown')
    expect(text('imu-where')).toBe('This backend does not report where the IMU is read')
    expect(has('imu-age')).toBe(false)
  })

  it('a failed poll keeps the last good reading, marked, and says how old it is', async () => {
    // Only the poll's interval and the clock are faked: flushPromises needs the real setImmediate.
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'Date'] })
    try {
      answer(ALTA)
      await mountCard()
      answer({ response: { status: 503, data: { detail: 'sensors starting' }, headers: {} } })
      await vi.advanceTimersByTimeAsync(3000)
      await flushPromises()
      expect(text('imu-source-error')).toContain('Could not read the IMU status: sensors starting')
      expect(text('imu-source-error')).toContain('What is shown is the last reading, 3.0 s old.')
      expect(text('imu-where')).toBe('Sense HAT on the Alta, over Ethernet')
      expect(wrapper!.get('[data-testid="imu-source-badge"]').classes()).toContain('badge--stale')
    } finally {
      vi.useRealTimers()
    }
  })

  it('an answer that is not an IMU status is said, not drawn', async () => {
    answer([])
    await mountCard()
    expect(text('imu-source-error')).toContain('not with an IMU status')
    expect(text('imu-source-badge')).toContain('Unavailable')
    expect(has('imu-source-facts')).toBe(false)
  })

  it('no answer at all: an error with Retry and nothing drawn as a source', async () => {
    answer({ response: { status: 503, data: { detail: 'sensors starting' }, headers: {} } })
    await mountCard()
    expect(text('imu-source-error')).toContain('Could not read the IMU status: sensors starting')
    expect(has('imu-source-facts')).toBe(false)
    answer(ALTA)
    await wrapper!.get('[data-testid="imu-source-retry"]').trigger('click')
    await flushPromises()
    expect(has('imu-source-error')).toBe(false)
    expect(text('imu-source-badge')).toContain('Real')
  })
})
