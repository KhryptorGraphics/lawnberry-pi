import type { TractorActuatorResponse } from '@/types/control'
import { describeApiFailure, type ApiFailure } from '@/utils/apiError'

/**
 * One queue for every lever and throttle write.
 *
 * Why one queue, and why serial:
 * - The backend rate-limits per client: the `/api/v2/tractor` bucket refills at
 *   10 requests/s (burst 30). A slider drag fires `input` dozens of times a
 *   second, so values are coalesced: only the latest value per channel is kept,
 *   and one request goes out at most every `minIntervalMs` (150 ms: at most
 *   6.7/s whatever is queued, refreshes included). The final value is always sent.
 * - Hold-to-run: the backend keeps a lever or throttle command in force only for
 *   its hold (`duration_ms`, sent as `holdMs`; the command deadman returns it to
 *   neutral / idle after that). While the operator still holds a control
 *   (`holding`), its value is re-sent every `resendMs`, well inside the hold, so
 *   a held slider never lapses and a closed tab or a dropped link stops the
 *   mower within one hold.
 * - `set_left_lever` rewrites the right lever with the last value the backend
 *   knows (and the reverse). Two lever requests in flight at once can put a
 *   lever back where it was, so at most one request is in flight, ever.
 * - Neutral is the safe direction: it jumps the queue, skips the interval and
 *   is retried if no answer came. It still waits for the one request in flight
 *   (a few ms on a LAN, never more than the request timeout).
 */
export type Channel = 'left' | 'right' | 'throttle'

export interface CommandSenderOptions {
  /** `holdMs` is set for a value off neutral/idle (send it as `duration_ms`). */
  send: (channel: Channel, value: number, holdMs?: number) => Promise<TractorActuatorResponse>
  /** Minimum gap between ordinary writes (refreshes included). */
  minIntervalMs?: number
  /** How long the mower keeps one write in force (the backend clamps it to its maximum). */
  holdMs?: number
  /** A held channel is re-sent this long after its last send (keep well under `holdMs`). */
  resendMs?: number
  /** Is the operator still holding this channel? Only a held channel is re-sent. */
  holding?: (channel: Channel) => boolean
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
export const SEND_INTERVAL_MS = 150
/** The backend's `command_deadman.max_hold_ms` (config/tractor.yaml). */
export const HOLD_MS = 2000
export const RESEND_MS = 500

export function createCommandSender(opts: CommandSenderOptions) {
  const minInterval = opts.minIntervalMs ?? SEND_INTERVAL_MS
  const holdMs = opts.holdMs ?? HOLD_MS
  const resendMs = opts.resendMs ?? RESEND_MS
  const holding = opts.holding ?? (() => false)
  const now = opts.now ?? (() => Date.now())

  // Insertion order is send order; re-setting a channel moves it to the back.
  const pending = new Map<Channel, number>()
  const neutralQueue: Array<{ channel: Channel; retriesLeft: number }> = []
  // Values off neutral that were sent, and when: re-sent while the operator holds them.
  const held = new Map<Channel, { value: number; sentAt: number }>()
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
    if (pending.size === 0) return refreshHeld(t)
    const wait = Math.max(lastSentAt + minInterval - t, blockedUntil - t)
    if (wait > 0) return schedule(wait)
    const [channel, value] = pending.entries().next().value as [Channel, number]
    pending.delete(channel)
    dispatch(channel, value, null)
  }

  /** Re-send the held channel that was sent longest ago once it is due; else wait for it. */
  function refreshHeld(t: number) {
    let due: Channel | null = null
    let next = Infinity
    for (const [channel, h] of held) {
      if (!holding(channel)) {
        held.delete(channel) // released: the deadman takes it back to neutral / idle
        continue
      }
      const at = h.sentAt + resendMs
      if (at > t) next = Math.min(next, at)
      else if (due === null || h.sentAt < held.get(due)!.sentAt) due = channel
    }
    if (due === null) {
      if (next < Infinity) schedule(next - t)
      return
    }
    const wait = Math.max(lastSentAt + minInterval - t, blockedUntil - t)
    if (wait > 0) return schedule(wait)
    dispatch(due, held.get(due)!.value, null)
  }

  function dispatch(
    channel: Channel,
    value: number,
    neutral: { channel: Channel; retriesLeft: number } | null
  ) {
    inFlight = true
    lastSentAt = now()
    if (value !== 0) held.set(channel, { value, sentAt: lastSentAt })
    else held.delete(channel)
    opts
      .send(channel, value, value !== 0 ? holdMs : undefined)
      .then((response) => {
        if (response.status === 'rejected') {
          pending.clear() // the reason will be the same for the next one
          held.delete(channel) // never keep re-sending a refused command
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
        held.delete(channel)
        if (!neutralQueue.some((n) => n.channel === channel)) {
          neutralQueue.push({ channel, retriesLeft: NEUTRAL_RETRIES })
        }
      }
      pump()
    },
    /** Drop every ordinary write that has not been sent (E-stop, lock). Neutral stays. */
    dropPending() {
      pending.clear()
      held.clear()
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
      held.clear()
    },
  }
}

export type CommandSender = ReturnType<typeof createCommandSender>
