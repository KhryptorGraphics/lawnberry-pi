import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { getControllers, rearmControllers } from '@/services/api'
import { useWebSocket } from '@/services/websocket'
import { controllersProblem, type ControllersStatus } from '@/types/controllers'
import { describeApiFailure, failureText, type ApiFailure } from '@/utils/apiError'
import { CONTROLLERS_STALE_MS, summariseLink, type LoadProblem } from '@/utils/controllerView'

export interface LoadError {
  kind: 'request-failed' | 'bad-response'
  text: string
}

export type RearmResult =
  | { ok: true }
  | { ok: false; failure: ApiFailure | null; text: string }

/**
 * Dual-controller status: one REST read for first paint, then the
 * `telemetry.controllers` topic (one message a second). Wired at store
 * creation, like useTractorStore, so `useControllersStore()` is live.
 *
 * Staleness is the client's clock against the client's receive time, never the
 * server timestamp (the mower's clock and the phone's are not in sync). Only a
 * valid payload refreshes it: an unreadable message must not keep the page
 * looking alive.
 */
export const useControllersStore = defineStore('controllers', () => {
  const status = ref<ControllersStatus | null>(null)
  const loading = ref(false)
  const error = ref<LoadError | null>(null)
  /** Client-clock ms of the last valid payload (REST or topic); null before the first. */
  const lastReceivedAt = ref<number | null>(null)
  const rejectedMessages = ref(0)
  const rearming = ref(false)

  const now = ref(Date.now())
  // Ticks so "stale" flips when nothing arrives; a computed on Date.now() would not.
  const clock = setInterval(() => {
    now.value = Date.now()
  }, 500)

  // Ordering guard: only ever compares two server timestamps with each other.
  let appliedServerTs = 0

  function apply(next: ControllersStatus, force: boolean) {
    lastReceivedAt.value = Date.now()
    now.value = lastReceivedAt.value
    error.value = null
    const ts = Date.parse(next.timestamp)
    // Strictly older is out of order: a tick built before a re-arm can arrive after its
    // answer. Equal is accepted (Date.parse keeps milliseconds of the backend's microseconds).
    if (!force && !Number.isNaN(ts) && ts < appliedServerTs) return
    status.value = next
    if (!Number.isNaN(ts)) appliedServerTs = ts
  }

  function onMessage(data: unknown) {
    const problem = controllersProblem(data)
    if (problem) {
      rejectedMessages.value += 1
      if (!status.value) {
        error.value = { kind: 'bad-response', text: `The controller update could not be read: ${problem}.` }
      }
      return // does NOT refresh lastReceivedAt
    }
    apply(data as ControllersStatus, false)
  }

  async function fetchStatus(): Promise<boolean> {
    loading.value = true
    try {
      const body = await getControllers()
      const problem = controllersProblem(body)
      if (problem) {
        error.value = {
          kind: 'bad-response',
          text: `The mower answered, but the controller status could not be read: ${problem}.`,
        }
        return false
      }
      // A direct read is ground truth: it wins over the ordering guard.
      apply(body as ControllersStatus, true)
      return true
    } catch (e) {
      error.value = {
        kind: 'request-failed',
        text: failureText(describeApiFailure(e), 'Could not read the controller status'),
      }
      return false
    } finally {
      loading.value = false
    }
  }

  /**
   * Clear the latched fault the backend reports (05-controller-api.md section 8).
   * The 200 body replaces the status; a refusal leaves it untouched and is
   * returned in the backend's own words. Nothing on the machine changes either way.
   */
  async function rearm(): Promise<RearmResult> {
    rearming.value = true
    try {
      const body = await rearmControllers()
      const problem = controllersProblem(body)
      if (problem) {
        void fetchStatus()
        return {
          ok: false,
          failure: null,
          text: `The mower answered, but the answer could not be read (${problem}). The state shown is being re-read; check it before trying again.`,
        }
      }
      apply(body as ControllersStatus, true)
      return { ok: true }
    } catch (e) {
      const failure = describeApiFailure(e)
      const text =
        failure.kind === 'refused'
          ? `Not cleared (HTTP ${failure.status}): ${failure.detail ?? 'refused with no reason given.'}`
          : failureText(failure, 'Clear the latched fault')
      return { ok: false, failure, text }
    } finally {
      rearming.value = false
    }
  }

  const receivedAgeMs = computed(() =>
    lastReceivedAt.value === null ? null : Math.max(0, now.value - lastReceivedAt.value)
  )
  const stale = computed(() => receivedAgeMs.value === null || receivedAgeMs.value > CONTROLLERS_STALE_MS)
  const problem = computed<LoadProblem>(() => (status.value ? 'none' : (error.value?.kind ?? 'none')))
  const summary = computed(() =>
    summariseLink({ status: status.value, stale: stale.value, problem: problem.value })
  )

  const ws = useWebSocket('telemetry')
  let unsubscribe: (() => void) | null = null

  function cleanup() {
    unsubscribe?.()
    unsubscribe = null
  }

  function initWebSocket() {
    cleanup()
    unsubscribe = ws.subscribe('telemetry.controllers', onMessage)
    void ws.connect?.()
  }

  /** Stop the clock and the subscription. The app never needs this; tests do. */
  function dispose() {
    clearInterval(clock)
    cleanup()
  }

  initWebSocket()

  return {
    status,
    loading,
    error,
    lastReceivedAt,
    receivedAgeMs,
    rejectedMessages,
    rearming,
    stale,
    summary,
    fetchStatus,
    rearm,
    initWebSocket,
    cleanup,
    dispose,
  }
})
