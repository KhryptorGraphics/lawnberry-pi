// Lever and throttle writes share one queue: coalesced under the backend's
// request-rate limit, never two in flight at once, the final value always sent,
// neutral first and without waiting for the interval.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createCommandSender, type Channel } from '@/composables/useCommandSender'
import type { TractorActuatorResponse } from '@/types/control'

const ok: TractorActuatorResponse = { status: 'ok' }
const INTERVAL = 650

function setup(send?: (c: Channel, v: number) => Promise<TractorActuatorResponse>) {
  const sent: Array<[Channel, number, number]> = []
  let inFlight = 0
  let maxInFlight = 0
  const impl =
    send ??
    (async () => {
      return ok
    })
  const spy = vi.fn(async (c: Channel, v: number) => {
    sent.push([c, v, Date.now()])
    inFlight++
    maxInFlight = Math.max(maxInFlight, inFlight)
    try {
      return await impl(c, v)
    } finally {
      inFlight--
    }
  })
  const events = {
    rejected: vi.fn(),
    failure: vi.fn(),
    accepted: vi.fn(),
    idle: vi.fn(),
  }
  const sender = createCommandSender({
    send: spy,
    minIntervalMs: INTERVAL,
    onRejected: events.rejected,
    onFailure: events.failure,
    onAccepted: events.accepted,
    onIdle: events.idle,
  })
  return { sender, spy, sent, events, maxInFlight: () => maxInFlight }
}

describe('createCommandSender', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('sends the first value at once and coalesces a burst to the latest', async () => {
    const t = setup()
    // a drag: 30 input events in 300 ms
    for (let i = 1; i <= 30; i++) {
      t.sender.set('left', i / 30)
      await vi.advanceTimersByTimeAsync(10)
    }
    expect(t.spy).toHaveBeenCalledTimes(1)
    expect(t.sent[0][1]).toBeCloseTo(1 / 30) // the leading edge goes out immediately

    await vi.advanceTimersByTimeAsync(INTERVAL)
    expect(t.spy).toHaveBeenCalledTimes(2)
    expect(t.sent[1][1]).toBe(1) // ...then only the LATEST value, intermediates dropped
  })

  it('never sends faster than the interval and stays under 2 requests per second', async () => {
    const t = setup()
    for (let ms = 0; ms < 5000; ms += 20) {
      t.sender.set('left', Math.sin(ms / 400))
      t.sender.set('right', Math.cos(ms / 400))
      await vi.advanceTimersByTimeAsync(20)
    }
    await vi.advanceTimersByTimeAsync(INTERVAL * 2)

    for (let i = 1; i < t.sent.length; i++) {
      expect(t.sent[i][2] - t.sent[i - 1][2]).toBeGreaterThanOrEqual(INTERVAL)
    }
    // 5.0 s of dragging plus the trailing writes
    expect(t.sent.length).toBeLessThanOrEqual(Math.ceil((5000 + INTERVAL * 2) / INTERVAL) + 1)
    const perSecond = t.sent.filter((s) => s[2] - t.sent[0][2] < 1000).length
    expect(perSecond).toBeLessThanOrEqual(2)
  })

  it('always sends the final value, even when it is set inside the quiet interval', async () => {
    const t = setup()
    t.sender.set('left', 0.3) // sent now
    await vi.advanceTimersByTimeAsync(100)
    t.sender.set('left', 0.5)
    t.sender.set('left', 0.8) // the final one, 100 ms after the first
    await vi.advanceTimersByTimeAsync(INTERVAL * 3)

    expect(t.sent.map((s) => s[1])).toEqual([0.3, 0.8])
  })

  it('keeps one request in flight at a time, so two lever writes never cross', async () => {
    const t = setup(() => new Promise((resolve) => setTimeout(() => resolve(ok), 300)))
    t.sender.set('left', 0.5)
    t.sender.set('right', -0.5)
    await vi.advanceTimersByTimeAsync(2000)

    expect(t.spy).toHaveBeenCalledTimes(2)
    expect(t.maxInFlight()).toBe(1)
  })

  describe('neutral', () => {
    it("is sent immediately, inside the quiet interval, and drops that lever's pending value", async () => {
      const t = setup()
      t.sender.set('left', 0.9) // sent now, opens the quiet interval
      await vi.advanceTimersByTimeAsync(50)
      t.sender.set('left', 0.95) // pending for 650 ms
      t.sender.neutral(['left'])
      await vi.advanceTimersByTimeAsync(0)

      expect(t.sent.map((s) => [s[0], s[1]])).toEqual([
        ['left', 0.9],
        ['left', 0],
      ])
      expect(t.sent[1][2] - t.sent[0][2]).toBeLessThan(INTERVAL)
      await vi.advanceTimersByTimeAsync(INTERVAL * 3)
      expect(t.sent).toHaveLength(2) // the 0.95 never goes out after neutral
    })

    it('jumps ahead of queued ordinary writes and waits only for the one in flight', async () => {
      let release!: () => void
      let first = true
      const t = setup(() =>
        first
          ? ((first = false), new Promise((resolve) => (release = () => resolve(ok))))
          : Promise.resolve(ok)
      )
      t.sender.set('left', 0.9) // in flight, unanswered
      t.sender.set('throttle', 0.5) // queued behind it
      t.sender.neutral(['left', 'right'])
      expect(t.spy).toHaveBeenCalledTimes(1) // serial: not two lever writes at once

      release()
      await vi.advanceTimersByTimeAsync(0)
      // neutral for both levers before the throttle, with no interval wait
      expect(t.sent.slice(1, 3).map((s) => [s[0], s[1]])).toEqual([
        ['left', 0],
        ['right', 0],
      ])
      await vi.advanceTimersByTimeAsync(INTERVAL * 2)
      expect(t.sent[3].slice(0, 2)).toEqual(['throttle', 0.5])
    })

    it('is retried when no answer came, then reported', async () => {
      const t = setup(() => Promise.reject(new Error('Network Error')))
      t.sender.neutral(['left'])
      await vi.advanceTimersByTimeAsync(5000)

      expect(t.spy).toHaveBeenCalledTimes(4) // 1 + 3 retries
      expect(t.events.failure).toHaveBeenCalledTimes(4)
      expect(t.events.failure.mock.calls.at(-1)?.[2]).toBe(false) // final: no more retries
    })

    it('still goes out after dispose (leaving the page must not drop the safe direction)', async () => {
      const t = setup()
      t.sender.dispose()
      t.sender.set('left', 0.7) // ordinary writes are refused
      t.sender.neutral(['left', 'right'])
      await vi.advanceTimersByTimeAsync(0)
      await vi.advanceTimersByTimeAsync(0)

      expect(t.sent.map((s) => [s[0], s[1]])).toEqual([
        ['left', 0],
        ['right', 0],
      ])
    })
  })

  describe('answers', () => {
    it('reports a refusal with the backend reason and drops what was queued behind it', async () => {
      const t = setup(async () => ({ status: 'rejected', reason: 'emergency stop active' }))
      t.sender.set('left', 0.5)
      await vi.advanceTimersByTimeAsync(0)
      t.sender.set('left', 0.6)
      t.sender.set('right', 0.4)
      t.sender.dropPending()
      await vi.advanceTimersByTimeAsync(INTERVAL * 3)

      expect(t.events.rejected).toHaveBeenCalledWith('left', 'emergency stop active')
      expect(t.spy).toHaveBeenCalledTimes(1)
    })

    it('a refusal clears the rest of the queue', async () => {
      const t = setup(async () => ({ status: 'rejected', reason: 'emergency stop active' }))
      t.sender.set('left', 0.5) // sent, refused
      t.sender.set('right', 0.4) // queued
      await vi.advanceTimersByTimeAsync(INTERVAL * 3)
      expect(t.spy).toHaveBeenCalledTimes(1)
    })

    it('on 429 keeps the latest value and sends it after Retry-After', async () => {
      let n = 0
      const t = setup(() =>
        ++n === 1
          ? Promise.reject({
              response: {
                status: 429,
                headers: { 'retry-after': '3' },
                data: { detail: 'Too many requests' },
              },
            })
          : Promise.resolve(ok)
      )
      t.sender.set('left', 0.5)
      await vi.advanceTimersByTimeAsync(0)
      expect(t.events.failure).toHaveBeenCalledTimes(1)
      expect(t.events.failure.mock.calls[0][1].kind).toBe('rate-limited')
      expect(t.events.failure.mock.calls[0][2]).toBe(true) // will retry

      await vi.advanceTimersByTimeAsync(2500)
      expect(t.spy).toHaveBeenCalledTimes(1) // still inside Retry-After
      await vi.advanceTimersByTimeAsync(600)
      expect(t.spy).toHaveBeenCalledTimes(2)
      expect(t.sent[1][1]).toBe(0.5)
    })

    it('on 429 does not resurrect a value the operator has already moved past', async () => {
      let n = 0
      const t = setup(() =>
        ++n === 1
          ? Promise.reject({ response: { status: 429, headers: { 'retry-after': '1' } } })
          : Promise.resolve(ok)
      )
      t.sender.set('left', 0.5)
      t.sender.set('left', 0.9) // moved on while the first was in flight
      await vi.advanceTimersByTimeAsync(3000)
      expect(t.sent.map((s) => s[1])).toEqual([0.5, 0.9])
    })

    it('does not retry an ordinary write that got no answer', async () => {
      const t = setup(() => Promise.reject(new Error('Network Error')))
      t.sender.set('left', 0.5)
      await vi.advanceTimersByTimeAsync(5000)
      expect(t.spy).toHaveBeenCalledTimes(1)
      expect(t.events.failure.mock.calls[0][2]).toBe(false)
    })

    it('says when the queue has drained', async () => {
      const t = setup()
      t.sender.set('left', 0.5)
      await vi.advanceTimersByTimeAsync(0)
      expect(t.events.idle).toHaveBeenCalledTimes(1)
      expect(t.sender.busy).toBe(false)
    })
  })
})
