// Hold-to-run (F06, SF-08): the mower keeps a lever / throttle command in force only for
// its hold (`duration_ms`, the backend's command deadman). The sender re-sends a channel the
// operator still holds well inside that hold, and stops re-sending the moment it is let go,
// so a closed tab or a dropped link stops the mower within one hold.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  HOLD_MS,
  RESEND_MS,
  SEND_INTERVAL_MS,
  createCommandSender,
  type Channel,
} from '@/composables/useCommandSender'
import type { TractorActuatorResponse } from '@/types/control'

const ok: TractorActuatorResponse = { status: 'ok' }

function setup(reply: () => Promise<TractorActuatorResponse> = async () => ok) {
  const held = new Set<Channel>()
  const sent: Array<{ channel: Channel; value: number; holdMs?: number; at: number }> = []
  const send = vi.fn(async (channel: Channel, value: number, holdMs?: number) => {
    sent.push({ channel, value, holdMs, at: Date.now() })
    return reply()
  })
  const rejected = vi.fn()
  const sender = createCommandSender({
    send,
    holding: (channel) => held.has(channel),
    onRejected: rejected,
  })
  return { held, sent, send, sender, rejected }
}

describe('createCommandSender hold-to-run', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('re-sends inside the backend hold, which the old 650 ms pacing could not', () => {
    // Three held channels at 650 ms apart came round every 1950 ms: a 500 ms deadman (and
    // even the 2 s maximum, with any latency) would lapse between two of them.
    expect(HOLD_MS).toBeLessThanOrEqual(2000) // the backend clamps to command_deadman.max_hold_ms
    expect(RESEND_MS * 1 + 3 * SEND_INTERVAL_MS).toBeLessThan(HOLD_MS / 2)
  })

  it('sends a value off neutral with the hold and none for neutral', async () => {
    const t = setup()
    t.sender.set('left', 0.5)
    await vi.advanceTimersByTimeAsync(0)
    t.sender.neutral(['left'])
    await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)

    expect(t.send.mock.calls[0]).toEqual(['left', 0.5, HOLD_MS])
    expect(t.send.mock.calls[1]).toEqual(['left', 0, undefined])
  })

  it('re-sends a held lever every RESEND_MS and stops as soon as it is let go', async () => {
    const t = setup()
    t.held.add('left')
    t.sender.set('left', 0.6)
    await vi.advanceTimersByTimeAsync(0)
    await vi.advanceTimersByTimeAsync(5 * RESEND_MS + 10)

    const lefts = t.sent.filter((s) => s.channel === 'left')
    expect(lefts.length).toBe(6) // the first send and five refreshes
    for (let i = 1; i < lefts.length; i++) {
      expect(lefts[i].value).toBe(0.6)
      expect(lefts[i].holdMs).toBe(HOLD_MS)
      expect(lefts[i].at - lefts[i - 1].at).toBeLessThanOrEqual(RESEND_MS + SEND_INTERVAL_MS)
    }

    t.held.delete('left') // the operator lets go
    const count = t.sent.length
    await vi.advanceTimersByTimeAsync(5 * HOLD_MS)
    expect(t.sent.length).toBe(count) // nothing more: the mower's deadman takes it back
  })

  it('keeps every one of three held channels inside its hold', async () => {
    const t = setup()
    for (const ch of ['left', 'right', 'throttle'] as Channel[]) {
      t.held.add(ch)
      t.sender.set(ch, 0.5)
    }
    await vi.advanceTimersByTimeAsync(10 * HOLD_MS)

    for (const ch of ['left', 'right', 'throttle'] as Channel[]) {
      const at = t.sent.filter((s) => s.channel === ch).map((s) => s.at)
      expect(at.length).toBeGreaterThan(10)
      const gaps = at.slice(1).map((a, i) => a - at[i])
      expect(Math.max(...gaps)).toBeLessThan(HOLD_MS)
    }
    // Paced: never more than one request per SEND_INTERVAL_MS, refreshes included.
    const all = t.sent.map((s) => s.at)
    const gaps = all.slice(1).map((a, i) => a - all[i])
    expect(Math.min(...gaps)).toBeGreaterThanOrEqual(SEND_INTERVAL_MS)
  })

  it('never re-sends a command the mower refused', async () => {
    const t = setup(async () => ({ status: 'rejected', reason: 'emergency stop active' }))
    t.held.add('left')
    t.sender.set('left', 0.6)
    await vi.advanceTimersByTimeAsync(5 * RESEND_MS)

    expect(t.send).toHaveBeenCalledTimes(1)
    expect(t.rejected).toHaveBeenCalledWith('left', 'emergency stop active')
  })

  it('drops the held refresh on an E-stop (dropPending) and on dispose', async () => {
    const t = setup()
    t.held.add('left')
    t.sender.set('left', 0.6)
    await vi.advanceTimersByTimeAsync(0)
    t.sender.dropPending()
    await vi.advanceTimersByTimeAsync(5 * RESEND_MS)
    expect(t.send).toHaveBeenCalledTimes(1)

    t.sender.set('right', 0.4)
    t.held.add('right')
    await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)
    t.sender.dispose()
    const count = t.send.mock.calls.length
    await vi.advanceTimersByTimeAsync(5 * RESEND_MS)
    expect(t.send.mock.calls.length).toBe(count)
  })

  it('a held value that moves is refreshed with the new value', async () => {
    const t = setup()
    t.held.add('throttle')
    t.sender.set('throttle', 0.3)
    await vi.advanceTimersByTimeAsync(SEND_INTERVAL_MS)
    t.sender.set('throttle', 0.7)
    await vi.advanceTimersByTimeAsync(2 * RESEND_MS)
    const last = t.sent[t.sent.length - 1]
    expect(last).toMatchObject({ channel: 'throttle', value: 0.7, holdMs: HOLD_MS })
  })
})
