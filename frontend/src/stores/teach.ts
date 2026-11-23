import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import type {
  TeachProblem,
  TeachRecordingRow,
  TeachReview,
  TeachSaved,
  TeachStartRequest,
  TeachStatus,
  TeachTrackPoint,
} from '@/types/teach'

// Teach-and-repeat. This store reads the recorder's status and sends the recorder's own
// commands (start / pause / resume / stop / discard / save). None of them moves the mower:
// the operator drives it by hand, and saving starts nothing.
const BASE = '/api/v2/teach'
const POLL_ACTIVE_MS = 1000
const POLL_IDLE_MS = 3000

export type TeachAction = 'start' | 'pause' | 'resume' | 'stop' | 'discard'

/** Enough of the shape that the page can draw it; anything else is "could not be read". */
function isStatus(body: unknown): body is TeachStatus {
  const b = body as Partial<TeachStatus> | null
  return (
    !!b &&
    typeof b.state === 'string' &&
    !!b.fix &&
    typeof b.fix === 'object' &&
    !!b.rejected &&
    typeof b.rejected === 'object' &&
    !!b.settings &&
    typeof b.settings === 'object'
  )
}

export const useTeachStore = defineStore('teach', () => {
  const api = useApiService()
  const status = ref<TeachStatus | null>(null)
  /** Every stored point of the active recording, in order (status sends only the new ones). */
  const track = ref<TeachTrackPoint[]>([])
  const recordings = ref<TeachRecordingRow[]>([])
  const review = ref<TeachReview | null>(null)
  const saved = ref<TeachSaved | null>(null)

  /** The status could not be read: shown with a Retry, and the page says the numbers are old. */
  const statusError = ref<string | null>(null)
  /** The last command or save that failed, in the backend's words. */
  const actionError = ref<string | null>(null)
  const reviewError = ref<string | null>(null)
  const listError = ref<string | null>(null)
  /** Problems a refused save carried (HTTP 422). */
  const saveProblems = ref<TeachProblem[]>([])
  const busy = ref<TeachAction | 'save' | 'delete' | null>(null)
  const reviewing = ref(false)

  const state = computed(() => status.value?.state ?? 'idle')
  const active = computed(() => state.value === 'recording' || state.value === 'paused')

  let timer: ReturnType<typeof setTimeout> | null = null
  let running = false

  function apply(next: TeachStatus) {
    const sameRecording = next.recording_id !== null && next.recording_id === status.value?.recording_id
    if (!sameRecording) track.value = []
    const from = Number.isInteger(next.track_from) ? next.track_from : 0
    const fresh = Array.isArray(next.track) ? next.track : []
    // Append only what continues the track we hold; anything else is taken whole on the next read.
    if (from <= track.value.length) track.value = [...track.value.slice(0, from), ...fresh]
    else track.value = []
    status.value = next
    statusError.value = null
  }

  async function refresh() {
    // Ask from the end of what we hold; from 0 when the recording may have changed.
    const since = status.value?.recording_id ? track.value.length : 0
    try {
      let body: unknown = (await api.get(`${BASE}/status`, { params: { since } })).data
      if (isStatus(body) && since > 0 && body.recording_id && body.recording_id !== status.value?.recording_id) {
        // A different recording than the one we asked about: read its whole track.
        body = (await api.get(`${BASE}/status`, { params: { since: 0 } })).data
      }
      if (!isStatus(body)) {
        statusError.value = 'Recorder status: the answer was not a recorder status.'
        return
      }
      apply(body)
    } catch (e) {
      statusError.value = failureMessage(e, 'Recorder status')
    }
  }

  function schedule() {
    if (!running) return
    timer = setTimeout(async () => {
      await refresh()
      schedule()
    }, active.value ? POLL_ACTIVE_MS : POLL_IDLE_MS)
  }
  async function start() {
    if (running) return
    running = true
    await Promise.all([refresh(), loadRecordings()])
    schedule()
  }
  function stop() {
    running = false
    if (timer) clearTimeout(timer)
    timer = null
  }

  async function command(action: TeachAction, body?: TeachStartRequest): Promise<boolean> {
    if (busy.value) return false
    busy.value = action
    actionError.value = null
    try {
      const next: unknown = (await api.post(`${BASE}/${action}`, body ?? {})).data
      if (action === 'start' || action === 'discard') {
        review.value = null
        saved.value = null
        saveProblems.value = []
        status.value = null // a new recording (or none): take the track whole
      }
      if (isStatus(next)) apply(next)
      else await refresh() // accepted, but the answer was not a status: read it
      if (action === 'stop' || action === 'discard') void loadRecordings()
      // The poll rate follows the state: do not wait out an idle interval after a start.
      if (running) {
        if (timer) clearTimeout(timer)
        schedule()
      }
      return true
    } catch (e) {
      actionError.value = failureMessage(e, WORDS[action])
      void refresh()
      return false
    } finally {
      busy.value = null
    }
  }

  async function loadRecordings() {
    try {
      const body = (await api.get(`${BASE}/recordings`)).data
      recordings.value = Array.isArray(body?.recordings) ? body.recordings : []
      listError.value = null
    } catch (e) {
      listError.value = failureMessage(e, 'Recordings')
    }
  }

  let reviewSeq = 0
  async function loadReview(id: string, simplify_tolerance_m: number, close: boolean) {
    const seq = ++reviewSeq
    reviewing.value = true
    try {
      const body = (await api.post(`${BASE}/recordings/${id}/review`, { simplify_tolerance_m, close })).data
      if (seq !== reviewSeq) return // a newer slider position has been asked for
      review.value = body as TeachReview
      reviewError.value = null
    } catch (e) {
      if (seq === reviewSeq) reviewError.value = failureMessage(e, 'Review')
    } finally {
      if (seq === reviewSeq) reviewing.value = false
    }
  }

  async function save(id: string, simplify_tolerance_m: number, close: boolean, name: string | null): Promise<boolean> {
    if (busy.value) return false
    busy.value = 'save'
    actionError.value = null
    saveProblems.value = []
    try {
      const body = (await api.post(`${BASE}/recordings/${id}/save`, { simplify_tolerance_m, close, name })).data
      saved.value = body.saved as TeachSaved
      if (body.review) review.value = body.review as TeachReview
      await Promise.all([refresh(), loadRecordings()])
      return true
    } catch (e) {
      // A refused save carries the problems that block it: {detail: {message, problems}}.
      const detail = (e as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail
      if (detail && typeof detail === 'object' && !Array.isArray(detail)) {
        const d = detail as { message?: unknown; problems?: unknown }
        saveProblems.value = Array.isArray(d.problems) ? (d.problems as TeachProblem[]) : []
        actionError.value = `Not saved: ${typeof d.message === 'string' ? d.message : 'the recording has problems.'}`
      } else {
        actionError.value = failureMessage(e, 'Save')
      }
      return false
    } finally {
      busy.value = null
    }
  }

  async function remove(id: string): Promise<boolean> {
    if (busy.value) return false
    busy.value = 'delete'
    actionError.value = null
    try {
      await api.delete(`${BASE}/recordings/${id}`)
      await loadRecordings()
      return true
    } catch (e) {
      actionError.value = failureMessage(e, 'Delete')
      return false
    } finally {
      busy.value = null
    }
  }

  async function loadTrack(id: string): Promise<TeachTrackPoint[] | null> {
    try {
      const body = (await api.get(`${BASE}/recordings/${id}`)).data
      return Array.isArray(body?.track) ? (body.track as TeachTrackPoint[]) : []
    } catch (e) {
      actionError.value = failureMessage(e, 'Recording')
      return null
    }
  }

  return {
    status,
    track,
    recordings,
    review,
    saved,
    statusError,
    actionError,
    reviewError,
    listError,
    saveProblems,
    busy,
    reviewing,
    state,
    active,
    start,
    stop,
    refresh,
    command,
    loadRecordings,
    loadReview,
    save,
    remove,
    loadTrack,
  }
})

const WORDS: Record<TeachAction, string> = {
  start: 'Start recording',
  pause: 'Pause',
  resume: 'Resume',
  stop: 'Stop',
  discard: 'Discard',
}
