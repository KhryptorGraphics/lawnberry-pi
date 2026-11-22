import { computed, getCurrentScope, onScopeDispose, ref, watch, type Ref } from 'vue'
import type { CrankEndReason, StarterReply } from '@/types/control'
import { describeApiFailure } from '@/utils/apiError'

/**
 * Press-and-hold starter (owner decision D6).
 *
 * The starter relay is on only while the operator holds the control. The
 * client calls start once, then keepalive about every 250 ms for as long as the
 * control is held. EVERY way the hold can end calls stop immediately; the
 * server's keepalive deadman (0.6 s) and the 5 s maximum are the backstop, not
 * the normal way a crank ends.
 *
 *   release        pointer up / key up
 *   cancel         pointercancel (the browser took the gesture, e.g. to scroll)
 *   leave          the pointer slid off the button
 *   blur           the button or the window lost focus
 *   hidden         page hidden (tab switch, screen off); sent as a keepalive fetch
 *   unmount        route change or component teardown
 *   locked         E-stop latched, revoked, disabled in config, or the link went stale
 *   failure        start or keepalive got no answer
 *
 * `held` is the operator's intent. `phase` is what the backend confirmed.
 */
export type ReleaseCause =
  | 'release'
  | 'cancel'
  | 'leave'
  | 'blur'
  | 'hidden'
  | 'unmount'
  | 'locked'
  | 'failure'

export interface CrankApi {
  start(): Promise<StarterReply>
  keepalive(crankId?: number, timeoutMs?: number): Promise<StarterReply>
  stop(opts?: { beacon?: boolean }): Promise<StarterReply | null>
}

export interface HoldToCrankOptions {
  api: CrankApi
  /** While this holds a reason, a hold is refused and a running one is released. */
  lockWhen?: Ref<string | null>
  /** Every reply the backend gave, for merging into the store. */
  onReply?: (reply: StarterReply) => void
  /** Listen on window/document for blur, hidden and pagehide (default true). */
  listenGlobally?: boolean
  now?: () => number
}

const KEEPALIVE_MS = 250
const DISPLAY_TICK_MS = 100
const STOP_RETRIES = 2
const STOP_RETRY_MS = 150
const REST_RE = /starter resting \(([\d.]+) s left\)/

export function useHoldToCrank(options: HoldToCrankOptions) {
  const { api, onReply } = options
  const now = options.now ?? (() => Date.now())

  const held = ref(false)
  const phase = ref<'idle' | 'starting' | 'cranking'>('idle')
  const elapsedS = ref(0)
  const maxCrankS = ref<number | null>(null)
  const keepaliveTimeoutS = ref<number | null>(null)
  /** The backend's own reason for refusing the last start. */
  const rejection = ref<string | null>(null)
  /** Counts down locally from the "(N s left)" the backend put in its refusal. */
  const restLeftS = ref<number | null>(null)
  /** Why the last crank ended, as the backend reported it. */
  const endReason = ref<CrankEndReason | null>(null)
  /** A request got no answer, or a stop was not confirmed. */
  const failure = ref<string | null>(null)

  let generation = 0
  let crankId: number | undefined
  let localStartMs = 0
  let restDeadlineMs = 0
  let keepaliveInFlight = false
  let keepaliveTimer: ReturnType<typeof setInterval> | null = null
  let displayTimer: ReturnType<typeof setInterval> | null = null
  let keepaliveMs = KEEPALIVE_MS

  function adopt(reply: StarterReply | null | undefined) {
    if (!reply) return
    onReply?.(reply)
    if (typeof reply.max_crank_s === 'number') maxCrankS.value = reply.max_crank_s
    if (typeof reply.keepalive_timeout_s === 'number') {
      keepaliveTimeoutS.value = reply.keepalive_timeout_s
      // Size the interval from the deadman the backend actually enforces.
      keepaliveMs = Math.max(
        50,
        Math.min(KEEPALIVE_MS, Math.floor((reply.keepalive_timeout_s * 1000) / 2.4))
      )
    }
    if (typeof reply.crank_id === 'number') crankId = reply.crank_id
    if (typeof reply.crank_elapsed_s === 'number' && reply.cranking) {
      localStartMs = now() - reply.crank_elapsed_s * 1000
    }
    if (reply.crank_end_reason) endReason.value = reply.crank_end_reason
  }

  function stopTimers() {
    if (keepaliveTimer) clearInterval(keepaliveTimer)
    if (displayTimer) clearInterval(displayTimer)
    keepaliveTimer = null
    displayTimer = null
  }

  function startTimers(myGen: number) {
    stopTimers()
    elapsedS.value = Math.max(0, (now() - localStartMs) / 1000)
    keepaliveTimer = setInterval(() => void keepaliveTick(myGen), keepaliveMs)
    displayTimer = setInterval(() => {
      elapsedS.value = Math.max(0, (now() - localStartMs) / 1000)
    }, DISPLAY_TICK_MS)
  }

  function startRestCountdown(secondsLeft: number) {
    restDeadlineMs = now() + secondsLeft * 1000
    restLeftS.value = secondsLeft
    if (displayTimer) clearInterval(displayTimer)
    displayTimer = setInterval(() => {
      const left = (restDeadlineMs - now()) / 1000
      if (left <= 0) {
        restLeftS.value = null
        if (displayTimer) clearInterval(displayTimer)
        displayTimer = null
      } else {
        restLeftS.value = left
      }
    }, DISPLAY_TICK_MS)
  }

  /** One stop request, retried a little: an unconfirmed stop is the worst outcome. */
  function sendStop(beacon: boolean) {
    const attempt = (left: number) => {
      api
        .stop(beacon ? { beacon: true } : undefined)
        .then((reply) => adopt(reply))
        .catch(() => {
          if (left > 0) {
            setTimeout(() => attempt(left - 1), STOP_RETRY_MS)
          } else {
            failure.value =
              'Release not confirmed. The starter drops by itself when the hold signal stops (under a second).'
          }
        })
    }
    attempt(STOP_RETRIES)
  }

  async function keepaliveTick(myGen: number) {
    if (myGen !== generation || !held.value || keepaliveInFlight) return
    keepaliveInFlight = true
    try {
      const timeoutMs = Math.round((keepaliveTimeoutS.value ?? 0.6) * 1000)
      const reply = await api.keepalive(crankId, timeoutMs)
      if (myGen !== generation || !held.value) return
      adopt(reply)
      if (reply.status !== 'ok' || reply.cranking === false) {
        // The backend ended the crank (maximum time, an interlock, an E-stop):
        // the relay is already off, so there is nothing to stop.
        held.value = false
        phase.value = 'idle'
        stopTimers()
      }
    } catch (error) {
      if (myGen !== generation || !held.value) return
      const f = describeApiFailure(error)
      failure.value =
        f.kind === 'no-answer'
          ? 'Lost contact with the mower. Starter released.'
          : `Hold refused: ${f.detail ?? `HTTP ${f.status}`}. Starter released.`
      release('failure')
    } finally {
      keepaliveInFlight = false
    }
  }

  function press() {
    if (held.value) return // key repeat, a second finger, a double pointerdown
    const lock = options.lockWhen?.value
    if (lock) {
      rejection.value = lock
      return
    }
    held.value = true
    generation += 1
    const myGen = generation
    rejection.value = null
    failure.value = null
    restLeftS.value = null
    endReason.value = null
    crankId = undefined
    phase.value = 'starting'
    api.start().then(
      (reply) => onStartReply(myGen, reply),
      (error) => onStartError(myGen, error)
    )
  }

  function onStartReply(myGen: number, reply: StarterReply) {
    adopt(reply)
    if (myGen !== generation || !held.value) {
      // Released while the request was in flight: the relay may have just come
      // on with nobody holding. Stop it now; the deadman is only the backup.
      if (reply.status === 'ok' && reply.cranking) sendStop(false)
      return
    }
    if (reply.status !== 'ok' || !reply.cranking) {
      held.value = false
      phase.value = 'idle'
      rejection.value = reply.reason ?? 'The mower refused to start cranking.'
      const rest = REST_RE.exec(rejection.value)
      if (rest) startRestCountdown(Number(rest[1]))
      return
    }
    phase.value = 'cranking'
    startTimers(myGen)
  }

  function onStartError(myGen: number, error: unknown) {
    const f = describeApiFailure(error)
    const stillHeld = myGen === generation && held.value
    if (stillHeld) {
      held.value = false
      phase.value = 'idle'
      stopTimers()
      failure.value =
        f.kind === 'no-answer'
          ? 'No answer from the mower. Starter released.'
          : `Start refused: ${f.detail ?? `HTTP ${f.status}`}.`
    }
    // Unknown outcome (the request may have reached the relay): stop.
    sendStop(false)
  }

  function release(cause: ReleaseCause) {
    if (!held.value) return // nothing held: no second stop for the same hold
    held.value = false
    phase.value = 'idle'
    stopTimers()
    sendStop(cause === 'hidden')
  }

  function onVisibility() {
    if (document.visibilityState === 'hidden') release('hidden')
  }
  const onWindowBlur = () => release('blur')
  const onPageHide = () => release('hidden')

  const listen = options.listenGlobally !== false && typeof window !== 'undefined'
  if (listen) {
    window.addEventListener('blur', onWindowBlur)
    window.addEventListener('pagehide', onPageHide)
    document.addEventListener('visibilitychange', onVisibility)
  }

  function dispose() {
    release('unmount')
    stopTimers()
    if (listen) {
      window.removeEventListener('blur', onWindowBlur)
      window.removeEventListener('pagehide', onPageHide)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }

  if (options.lockWhen) {
    watch(
      options.lockWhen,
      (reason) => {
        if (reason) release('locked')
      },
      { flush: 'sync' }
    )
  }
  if (getCurrentScope()) onScopeDispose(dispose)

  return {
    held,
    phase,
    elapsedS,
    maxCrankS,
    keepaliveTimeoutS,
    rejection,
    restLeftS,
    endReason,
    failure,
    cranking: computed(() => phase.value === 'cranking'),
    /** True while the start request has not been answered yet. */
    starting: computed(() => phase.value === 'starting'),
    press,
    release,
    dispose,
  }
}
