import type { TractorActuatorResponse } from '@/types/control'
import { describeApiFailure, type ApiFailure } from '@/utils/apiError'

/**
 * One queue for every lever and throttle write.
 *
 * Why one queue, and why serial:
 * - The backend rate-limits per client, not per route: the default bucket
 *   refills at 2 requests/s (burst 20) and is shared by every call this client
 *   makes. A slider drag fires `input` dozens of times a second, so values are
 *   coalesced: only the latest value per channel is kept, and one request goes
 *   out at most every `minIntervalMs`. The final value is always sent.
 * - `set_left_lever` rewrites the right lever with the last value the backend
 *   knows (and the reverse). Two lever requests in flight at once can put a
 *   lever back where it was, so at most one request is in flight, ever.
 * - Neutral is the safe direction: it jumps the queue, skips the interval and
 *   is retried if no answer came. It still waits for the one request in flight
 *   (a few ms on a LAN, never more than the request timeout).
 */
export type Channel = 'left' | 'right' | 'throttle'

export interface CommandSenderOptions {
  send: (channel: Channel, value: number) => Promise<TractorActuatorResponse>
  /** Minimum gap between ordinary writes. 650 ms is 1.5/s: under the 2/s refill, with headroom. */
  minIntervalMs?: number
  /** The backend said no (HTTP 200, status 'rejected'). Pending ordinary writes are dropped. */
  onRejected?: (channel: Channel, reason: string) => void
  /** The request failed: no answer, 429, or an HTTP error. */
  onFailure?: (channel: Channel, failure: ApiFailure, willRetry: boolean) => void
  /** Nothing is queued or in flight any more. */
  onIdle?: () => void
  /** An 'ok' answer. */
  onAccepted?: (channel: Channel, value: number, response: TractorActuatorResponse) => void
  now?: () => number
}

const NEUTRAL_RETRIES = 3
const NEUTRAL_RETRY_MS = 400

export function createCommandSender(opts: CommandSenderOptions) {
  const minInterval = opts.minIntervalMs ?? 650
  const now = opts.now ?? (() => Date.now())

  // Insertion order is send order; re-setting a channel moves it to the back.
  const pending = new Map<Channel, number>()
  const neutralQueue: Array<{ channel: Channel; retriesLeft: number }> = []
  let inFlight = false
  let timer: ReturnType<typeof setTimeout> | null = null
  let lastSentAt = -Infinity
  let blockedUntil = 0
  let closed = false

  function clearTimer() {
    if (timer) clearTimeout(timer)
    timer = null
  }

  function schedule(waitMs: number) {
    clearTimer()
    timer = setTimeout(
      () => {
        timer = null
        pump()
      },
      Math.max(0, waitMs)
    )
  }

  function pump() {
    if (inFlight) return
    clearTimer()
    const t = now()
    // Neutral first, with no interval wait. A 429 still holds it until Retry-After.
    if (neutralQueue.length > 0) {
      if (t < blockedUntil) return schedule(blockedUntil - t)
      const item = neutralQueue.shift()!
      return dispatch(item.channel, 0, item)
    }
    if (pending.size === 0) return
    const wait = Math.max(lastSentAt + minInterval - t, blockedUntil - t)
    if (wait > 0) return schedule(wait)
    const [channel, value] = pending.entries().next().value as [Channel, number]
    pending.delete(channel)
    dispatch(channel, value, null)
  }

  function dispatch(
    channel: Channel,
    value: number,
    neutral: { channel: Channel; retriesLeft: number } | null
  ) {
    inFlight = true
    lastSentAt = now()
    opts
      .send(channel, value)
      .then((response) => {
        if (response.status === 'rejected') {
          pending.clear() // the reason will be the same for the next one
          opts.onRejected?.(channel, response.reason)
        } else {
          opts.onAccepted?.(channel, value, response)
        }
      })
      .catch((error) => {
        const failure = describeApiFailure(error)
        if (failure.kind === 'rate-limited') {
          blockedUntil = now() + (failure.retryAfterS ?? 1) * 1000
        }
        if (neutral) {
          // Safe direction: keep trying a few times.
          const willRetry = neutral.retriesLeft > 0
          if (willRetry) {
            neutralQueue.unshift({ channel, retriesLeft: neutral.retriesLeft - 1 })
            blockedUntil = Math.max(blockedUntil, now() + NEUTRAL_RETRY_MS)
          }
          opts.onFailure?.(channel, failure, willRetry)
        } else {
          // Keep the value unless the operator has already moved on.
          const willRetry = failure.kind === 'rate-limited' && !pending.has(channel)
          if (willRetry) pending.set(channel, value)
          opts.onFailure?.(channel, failure, willRetry)
        }
      })
      .finally(() => {
        inFlight = false
        pump()
        if (!inFlight && pending.size === 0 && neutralQueue.length === 0) opts.onIdle?.()
      })
  }

  return {
    /** Latest value wins; sent at the next free slot. */
    set(channel: Channel, value: number) {
      if (closed) return
      pending.delete(channel)
      pending.set(channel, value)
      pump()
    },
    /** Neutral now (jumps the queue; any pending write for those levers is dropped). */
    neutral(channels: Channel[]) {
      for (const channel of channels) {
        pending.delete(channel)
        if (!neutralQueue.some((n) => n.channel === channel)) {
          neutralQueue.push({ channel, retriesLeft: NEUTRAL_RETRIES })
        }
      }
      pump()
    },
    /** Drop every ordinary write that has not been sent (E-stop, lock). Neutral stays. */
    dropPending() {
      pending.clear()
    },
    get busy() {
      return inFlight || pending.size > 0 || neutralQueue.length > 0
    },
    /**
     * Stop taking ordinary writes. Neutral already queued (or asked for after
     * this) still goes out: leaving a page must never drop the safe direction.
     */
    dispose() {
      closed = true
      pending.clear()
    },
  }
}

export type CommandSender = ReturnType<typeof createCommandSender>
