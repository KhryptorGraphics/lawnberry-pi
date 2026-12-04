import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  clearEmergencyStop,
  emergencyStop as postEmergencyStop,
  getTractorState,
  tractorAuthorize,
  tractorBlade,
  tractorLeftLever,
  tractorRightLever,
  tractorStopEngine,
  tractorThrottle,
} from '../services/api'
import { useWebSocket } from '../services/websocket'
import type { StarterReply, TractorActuatorResponse, TractorState } from '../types/control'
import { useSystemStore } from './system'
import { describeApiFailure } from '../utils/apiError'

// How long to distrust incoming telemetry.tractor WS ticks after a local
// emergency-stop/revoke: long enough to bridge an in-flight, pre-action tick
// that hasn't yet been superseded by the server's own next tick, short enough
// that a real subsequent tick (telemetry runs at several Hz elsewhere in this
// app) takes back over quickly.
// ponytail: fixed window, not adaptive to observed WS latency — revisit if
// field testing on the real tractor shows it's too short or too long.
const EMERGENCY_SUPPRESS_WINDOW_MS = 2000

export const useTractorStore = defineStore('tractor', () => {
  const state = ref<TractorState | null>(null)
  const isLoading = ref(false)
  const error = ref<string | null>(null)
  // Client-clock time the tractor state last arrived (a telemetry.tractor tick,
  // whether or not the ordering guard kept it, or a REST read). This is "is the
  // link alive", never "is it newer".
  const lastSeenAt = ref<number | null>(null)

  // Ordering guard for ordinary WS ticks: only ever compares two server-issued
  // last_updated timestamps against each other, never against the client clock —
  // mixing clocks would let a stale tick with a server timestamp numerically
  // ahead of a skewed client clock slip through.
  let lastAppliedServerTs = 0

  // Second line of defense, and the primary guard for the local-optimistic
  // emergency write specifically: POST /tractor/emergency-stop and
  // /tractor/revoke's responses don't carry last_updated, so there is no server
  // timestamp to anchor a comparison to for that write. See tractorStore.spec.ts.
  let emergencySuppressUntil = 0

  function parseTimestamp(value: unknown): number {
    if (typeof value !== 'string') return NaN
    return Date.parse(value)
  }

  /** Apply an incoming telemetry.tractor WS tick, fail-closed. */
  function applyIncomingTick(tick: TractorState | null | undefined) {
    if (!tick) return
    lastSeenAt.value = Date.now()
    const tickTs = parseTimestamp(tick.last_updated)
    if (Number.isNaN(tickTs)) return // can't verify ordering: drop it
    // Strictly older is stale. EQUAL is not: the backend bumps last_updated only
    // on an actuator call, a crank end and an E-stop, so authorize/revoke and
    // crank_elapsed_s change under an unchanged timestamp. Ticks arrive in order
    // on one socket, so an equal-timestamp tick is the newer reading.
    if (tickTs < lastAppliedServerTs) return
    if (Date.now() < emergencySuppressUntil) return // just issued a local e-stop/revoke: distrust all incoming ticks
    state.value = tick
    lastAppliedServerTs = tickTs
  }

  async function fetchState() {
    isLoading.value = true
    error.value = null
    try {
      const result = await getTractorState()
      // A direct REST fetch is ground truth, not a "tick" — it always wins,
      // suppress window or not, and re-anchors the ordering guard.
      state.value = result
      lastSeenAt.value = Date.now()
      const ts = parseTimestamp(result.last_updated)
      if (!Number.isNaN(ts)) lastAppliedServerTs = ts
      return result
    } catch (e: any) {
      error.value = e?.message || 'Failed to load tractor state'
      throw e
    } finally {
      isLoading.value = false
    }
  }

  /** Merge every field an 'ok' actuator response echoes back (e.g. a lever
   * change also echoes blade_engaged when ROS auto-disengages it). Never
   * mutates on a 'rejected' response. Loosely typed at this boundary by
   * design — see TractorActuatorResponse. */
  function mergeOkFields(result: TractorActuatorResponse): TractorActuatorResponse {
    if (result.status === 'ok' && state.value) {
      const fields: Record<string, unknown> = { ...result }
      delete fields.status
      Object.assign(state.value, fields as Partial<TractorState>)
    }
    return result
  }

  // `holdMs`: how long the mower keeps the command in force (its command deadman).
  async function setLeftLever(value: number, holdMs?: number) {
    return mergeOkFields(await tractorLeftLever(value, holdMs))
  }
  async function setRightLever(value: number, holdMs?: number) {
    return mergeOkFields(await tractorRightLever(value, holdMs))
  }
  async function setThrottle(value: number, holdMs?: number) {
    return mergeOkFields(await tractorThrottle(value, holdMs))
  }
  async function setBlade(engaged: boolean) {
    return mergeOkFields(await tractorBlade(engaged))
  }
  /** Fold a starter reply (start / keepalive / stop) into local state. Never on a refusal. */
  function applyStarterReply(reply: StarterReply) {
    if (reply.status !== 'ok' || !state.value) return
    const s = state.value
    if (typeof reply.cranking === 'boolean') s.cranking = reply.cranking
    if (typeof reply.crank_id === 'number') s.crank_id = reply.crank_id
    if (typeof reply.crank_elapsed_s === 'number') s.crank_elapsed_s = reply.crank_elapsed_s
    if (reply.crank_end_reason !== undefined) s.crank_end_reason = reply.crank_end_reason
    if (reply.engine) s.engine = reply.engine
  }
  /** Marks the engine off in software; the backend has no engine-kill output. */
  async function stopEngine() {
    return mergeOkFields(await tractorStopEngine())
  }

  async function authorize() {
    const result = await tractorAuthorize(true)
    if (result.status === 'authorized' && state.value) {
      state.value.authorized = true
    }
    return result
  }

  async function revoke() {
    // Deauthorizing is the safe direction: show it immediately, and don't trust
    // an incoming tick that would silently re-authorize for a short window.
    if (state.value) state.value.authorized = false
    emergencySuppressUntil = Date.now() + EMERGENCY_SUPPRESS_WINDOW_MS
    const result = await tractorAuthorize(false)
    await fetchState().catch(() => undefined)
    return result
  }

  // --- Emergency stop: the one state owner -------------------------------
  // The app-shell E-stop control and the Tractor page both call emergencyStop()
  // here, which calls the single emergencyStop() in services/api.
  //   idle     nothing in flight
  //   sending  POST in flight
  //   failed   the POST did not succeed: the stop is NOT confirmed
  const estopRequest = ref<'idle' | 'sending' | 'failed'>('idle')
  // Latch as last confirmed by the backend when no TractorState is loaded.
  const estopFallback = ref<boolean | null>(null)
  // The latch is set but the backend could not confirm every actuator safe: it
  // answers HTTP 500 with a `detail` naming them. null: none, or not reported.
  // Read from the backend's working tree; see the report. Never hidden behind "latched".
  const estopPartial = ref<string | null>(null)

  /** true latched, false clear, null not known. Never guessed. */
  const estopLatched = computed<boolean | null>(() => {
    if (state.value) return state.value.emergency_stop_active
    if (estopFallback.value !== null) return estopFallback.value
    const safety = useSystemStore().safetyState
    if (safety === 'emergency_stop') return true
    if (safety === 'nominal') return false
    return null
  })

  /**
   * A stop that has not been confirmed on every output. The HTTP state says so directly; the WebSocket
   * payload carries the same fact only as the `stop_confirmed` interlock, so read both.
   */
  const stopConfirmedInterlock = computed(() =>
    state.value?.interlocks?.find((i) => i.id === 'stop_confirmed') ?? null
  )
  const stopUnconfirmed = computed<boolean>(
    () => state.value?.stop_unconfirmed === true || stopConfirmedInterlock.value?.state === 'unmet'
  )
  const stopUnconfirmedFor = computed<string[]>(() => state.value?.stop_unconfirmed_for ?? [])
  const stopUnconfirmedDetail = computed<string | null>(() => stopConfirmedInterlock.value?.detail ?? null)

  // What the latch and authorisation were before the first unanswered press.
  // Taken once per burst: a second press while one is in flight must not
  // snapshot the first press's optimistic "latched".
  let preStop: { emergency_stop_active: boolean; authorized: boolean } | null = null
  let stopsInFlight = 0
  let stopSeq = 0

  async function emergencyStop() {
    const seq = ++stopSeq
    stopsInFlight++
    estopRequest.value = 'sending'
    if (state.value) {
      if (!preStop) {
        preStop = {
          emergency_stop_active: state.value.emergency_stop_active,
          authorized: state.value.authorized,
        }
      }
      // Lock the local controls at once (safe direction). This is not shown as
      // a confirmed latch: estopRequest stays 'sending' until the backend answers.
      state.value.emergency_stop_active = true
      state.value.authorized = false
    }
    emergencySuppressUntil = Date.now() + EMERGENCY_SUPPRESS_WINDOW_MS
    try {
      const result = await postEmergencyStop()
      stopsInFlight--
      preStop = null
      estopFallback.value = true
      estopPartial.value = null
      if (seq === stopSeq) estopRequest.value = 'idle'
      await fetchState().catch(() => undefined)
      return result
    } catch (e) {
      stopsInFlight--
      // Only the last press of a burst decides: an earlier failure must not
      // undo a later press that is still in flight or already confirmed.
      if (seq === stopSeq && stopsInFlight === 0) {
        // The stop did not land. Never leave a latch on screen that the backend
        // has not confirmed: put back what we had, then ask for the truth.
        emergencySuppressUntil = 0
        if (preStop && state.value) {
          state.value.emergency_stop_active = preStop.emergency_stop_active
          state.value.authorized = preStop.authorized
        }
        preStop = null
        estopRequest.value = 'failed'
        const failure = describeApiFailure(e)
        const partial = failure.status === 500 ? failure.detail : null
        const truth = await fetchState().catch(() => null)
        // The POST may have landed although its answer was lost.
        if (truth?.emergency_stop_active && seq === stopSeq) {
          estopRequest.value = 'idle'
          estopPartial.value = partial // latched, but not everything is confirmed safe
        }
      }
      throw e
    }
  }

  async function clearEmergency() {
    // Unwinding direction: wait for real confirmation before showing "cleared".
    const result = await clearEmergencyStop()
    if (result.status === 'ok') {
      estopFallback.value = false
      estopPartial.value = null
      estopRequest.value = 'idle'
      await fetchState().catch(() => undefined)
    }
    return result
  }

  // WebSocket wiring — eager, mirroring useControlStore's pattern so
  // `const tractor = useTractorStore()` gives live updates for free.
  const ws = useWebSocket('telemetry')
  let unsubscribeFn: (() => void) | null = null

  function initWebSocket() {
    cleanup()
    unsubscribeFn = ws.subscribe('telemetry.tractor', (msg) => {
      applyIncomingTick(msg?.tractor)
    })
    ws.connect?.()
  }

  function cleanup() {
    if (unsubscribeFn) {
      unsubscribeFn()
      unsubscribeFn = null
    }
  }

  initWebSocket()

  return {
    state,
    isLoading,
    error,
    lastSeenAt,
    fetchState,
    setLeftLever,
    setRightLever,
    setThrottle,
    setBlade,
    applyStarterReply,
    stopEngine,
    authorize,
    revoke,
    emergencyStop,
    clearEmergency,
    estopRequest,
    estopPartial,
    estopLatched,
    stopUnconfirmed,
    stopUnconfirmedFor,
    stopUnconfirmedDetail,
    initWebSocket,
    cleanup,
  }
})
