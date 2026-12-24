import { defineStore } from 'pinia'
import { computed, ref, watch } from 'vue'
import apiService from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import type { MissionReason } from '@/utils/missionText'
import { useTractorStore } from '@/stores/tractor'
import type { ObstacleHold } from '@/types/control'

// Define the types right in the store file for simplicity
export interface Waypoint {
  id: string
  lat: number
  lon: number
  blade_on: boolean
  speed: number // 0-100%
}

export interface Mission {
  id: string
  name: string
  waypoints: Waypoint[]
  created_at: string
}

// GET /api/v2/missions/{id}/status (response_model=MissionStatus, backend/src/models/mission.py).
// The backend's own states: idle, running, paused, completed, aborted, failed.
// WHY it is paused or failed comes in the reason fields
// (06-backend-state-additions.md section 4), always present, null when there is none.
export type { MissionReason }

export interface MissionStatus {
  mission_id: string
  status: string
  current_waypoint_index?: number | null
  completion_percentage: number
  pause_reason?: MissionReason | null
  failure_reason?: MissionReason | null
  /** The sentence for the operator. */
  reason_detail?: string | null
  /** Set while it is running and the obstacle stop keeps the mower standing. */
  obstacle_hold?: ObstacleHold | null
}

// The two refusals this page can see coming from the tractor state, so the Start
// button says why before it is pressed. The sentences are the backend's own 409
// `detail` (checked against the SIM backend, 2026-11-22). Everything else (not
// authorised, no boundary, wrong state) is the backend's to refuse: POST /start
// answers 409 {detail, reason} before any state changes, and that detail is shown.
export const ENGINE_NOT_RUNNING_REASON =
  'Cannot start: the engine is not running (start it with the key first).'
export const ESTOP_LATCHED_REASON =
  'Emergency stop active - clear it before starting or resuming a mission.'
/** Said when a mission turns to "failed" and the status carries no reason_detail. */
export const FAILED_WITHOUT_REASON =
  'The mission failed right after starting. The backend does not say why; the usual causes are the engine not running or the E-stop latched.'

const CONFIRM_RUNNING_POLLS = 3
const CONFIRM_RUNNING_GAP_MS = 700

export const useMissionStore = defineStore('mission', () => {
  const tractor = useTractorStore()

  const waypoints = ref<Waypoint[]>([])
  const currentMission = ref<Mission | null>(null)
  /** Backend states, plus 'starting' while a start has not been confirmed by a status read. */
  const missionStatus = ref('') // '', idle, starting, running, paused, completed, aborted, failed
  const progress = ref(0) // 0-100%
  const waypointIndex = ref<number | null>(null)
  /** Every mission the backend holds (in memory: lost on a backend restart). */
  const missions = ref<Mission[]>([])
  const statuses = ref<Record<string, MissionStatus>>({})
  const loading = ref(false)
  const loadError = ref<string | null>(null)
  /** The reason the last start/resume/pause/abort was refused or failed. Shown next to the controls. */
  const lastError = ref<string | null>(null)
  /** Seen running when the E-stop latched, client-side. The backend does not record the cause. */
  const sawEstopWhileRunning = ref(false)
  let statusPollInterval: ReturnType<typeof setInterval> | null = null

  // --- waypoints being drawn -------------------------------------------------
  /** Unique per waypoint. A timestamp is not: two waypoints can share a millisecond. */
  const newWaypointId = (): string =>
    globalThis.crypto?.randomUUID?.() ??
    `wp-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`

  const addWaypoint = (lat: number, lon: number) => {
    const newWaypoint: Waypoint = {
      id: newWaypointId(),
      lat,
      lon,
      blade_on: false,
      speed: 50,
    }
    waypoints.value.push(newWaypoint)
  }

  const removeWaypoint = (id: string) => {
    waypoints.value = waypoints.value.filter((wp) => wp.id !== id)
  }

  const updateWaypoint = (updatedWaypoint: Waypoint) => {
    const index = waypoints.value.findIndex((wp) => wp.id === updatedWaypoint.id)
    if (index !== -1) {
      waypoints.value[index] = updatedWaypoint
    }
  }

  const reorderWaypoints = (newOrder: Waypoint[]) => {
    waypoints.value = newOrder
  }

  const removeLastWaypoint = () => {
    if (waypoints.value.length > 0) {
      waypoints.value = waypoints.value.slice(0, -1)
    }
  }

  const clearWaypoints = () => {
    waypoints.value = []
  }

  // --- what the machine says about starting ----------------------------------
  /** null: nothing stops a start. Otherwise the reason, in the backend's words. */
  const startRefusal = computed<string | null>(() => {
    const s = tractor.state
    if (tractor.estopLatched === true) return ESTOP_LATCHED_REASON
    // The tractor is read from /tractor/state; when it is unknown we do not guess, the backend decides.
    if (s && s.enabled && !s.engine_running) return ENGINE_NOT_RUNNING_REASON
    return null
  })

  const resumeRefusal = computed<string | null>(() =>
    tractor.estopLatched === true ? ESTOP_LATCHED_REASON : null
  )

  /** The backend's own reason for the current mission's pause or failure, when it sends one. */
  const currentReason = computed(() => {
    const id = currentMission.value?.id
    const st = id ? statuses.value[id] : undefined
    if (!st || (!st.pause_reason && !st.failure_reason)) return null
    return {
      pause: st.pause_reason ?? null,
      failure: st.failure_reason ?? null,
      detail: st.reason_detail ?? null,
    }
  })

  /** Why the current mission stands although it is running, and since when. */
  const currentHold = computed<ObstacleHold | null>(() => {
    const id = currentMission.value?.id
    const st = id ? statuses.value[id] : undefined
    if (missionStatus.value !== 'running' || st?.status !== 'running') return null
    return st.obstacle_hold ?? null
  })

  /** Paused, and the E-stop is the likely cause. Inferred: the backend does not record why. */
  const pausedByEstop = computed(
    () =>
      missionStatus.value === 'paused' &&
      (sawEstopWhileRunning.value || tractor.estopLatched === true)
  )

  watch(
    () => tractor.estopLatched,
    (latched) => {
      if (
        latched === true &&
        (missionStatus.value === 'running' || missionStatus.value === 'starting')
      ) {
        sawEstopWhileRunning.value = true
      }
    }
  )

  // --- backend calls -----------------------------------------------------------
  const applyStatus = (status: MissionStatus) => {
    statuses.value = { ...statuses.value, [status.mission_id]: status }
    if (currentMission.value?.id === status.mission_id) {
      missionStatus.value = status.status
      progress.value = status.completion_percentage ?? 0
      waypointIndex.value = status.current_waypoint_index ?? null
    }
  }

  const loadMissions = async () => {
    loading.value = true
    loadError.value = null
    try {
      const list = (await apiService.get<Mission[]>('/api/v2/missions/list')).data
      missions.value = Array.isArray(list) ? list : []
      const found = await Promise.all(
        missions.value.map(async (m) => {
          try {
            return (await apiService.get<MissionStatus>(`/api/v2/missions/${m.id}/status`)).data
          } catch {
            return null
          }
        })
      )
      const next: Record<string, MissionStatus> = {}
      for (const s of found) if (s) next[s.mission_id] = s
      statuses.value = next
      // After a reload nothing is selected, and a paused mission would be unreachable. One chosen
      // before the page was left is taken up again: the polling stopped with the page.
      const chosen = currentMission.value?.id
      if (!chosen) {
        const active =
          missions.value.find((m) => next[m.id]?.status === 'running') ??
          missions.value.find((m) => next[m.id]?.status === 'paused')
        if (active) selectMission(active.id)
      } else if (next[chosen]) {
        selectMission(chosen)
      }
    } catch (error) {
      missions.value = []
      loadError.value = failureMessage(error, 'Could not load missions')
    } finally {
      loading.value = false
    }
  }

  const selectMission = (id: string) => {
    const mission = missions.value.find((m) => m.id === id)
    if (!mission) return
    currentMission.value = mission
    const st = statuses.value[id]
    missionStatus.value = st?.status ?? 'idle'
    progress.value = st?.completion_percentage ?? 0
    waypointIndex.value = st?.current_waypoint_index ?? null
    lastError.value = null
    if (missionStatus.value === 'running' || missionStatus.value === 'paused') startStatusPolling()
  }

  const createMission = async (name: string) => {
    lastError.value = null
    try {
      const response = await apiService.post<Mission>('/api/v2/missions/create', {
        name,
        waypoints: waypoints.value,
      })
      currentMission.value = response.data
      missions.value = [...missions.value, response.data]
      missionStatus.value = 'idle'
      progress.value = 0
      return true
    } catch (error) {
      lastError.value = failureMessage(error, 'Mission not created')
      return false
    }
  }

  const pollMissionStatus = async () => {
    if (!currentMission.value) return
    try {
      const response = await apiService.get<MissionStatus>(
        `/api/v2/missions/${currentMission.value.id}/status`
      )
      applyStatus(response.data)
      const s = response.data.status
      if (s === 'completed' || s === 'aborted' || s === 'failed') stopStatusPolling()
    } catch {
      // A missed poll is not a state change; the next one decides. An old hold is not left up,
      // though: the mower it calls standing may drive again by now.
      const id = currentMission.value?.id
      const st = id ? statuses.value[id] : undefined
      if (id && st?.obstacle_hold) {
        statuses.value = { ...statuses.value, [id]: { ...st, obstacle_hold: null } }
      }
    }
  }

  const startStatusPolling = () => {
    if (statusPollInterval) return
    statusPollInterval = setInterval(pollMissionStatus, 2000)
  }

  const stopStatusPolling = () => {
    if (statusPollInterval) {
      clearInterval(statusPollInterval)
      statusPollInterval = null
    }
  }

  /**
   * Start the current mission. A refusal is a 409 with the backend's sentence
   * (E-stop, not authorised, engine not running, boundary, wrong state); 404 is
   * an unknown mission. A 200 is still not announced as running until a status
   * read says so: the mission can fail inside its task afterwards.
   */
  const startCurrentMission = async (): Promise<{ ok: boolean; reason: string | null }> => {
    if (!currentMission.value) return { ok: false, reason: 'No mission is selected.' }
    lastError.value = null
    if (startRefusal.value) {
      lastError.value = startRefusal.value
      return { ok: false, reason: startRefusal.value }
    }
    try {
      await apiService.post(`/api/v2/missions/${currentMission.value.id}/start`, {})
    } catch (error) {
      lastError.value = failureMessage(error, 'Mission not started')
      return { ok: false, reason: lastError.value }
    }
    sawEstopWhileRunning.value = false
    missionStatus.value = 'starting'
    for (let i = 0; i < CONFIRM_RUNNING_POLLS; i++) {
      await pollMissionStatus()
      if (missionStatus.value === 'failed') {
        // The status says why (failure_reason + reason_detail) on this backend.
        const why = statuses.value[currentMission.value.id]?.reason_detail || FAILED_WITHOUT_REASON
        lastError.value = why
        return { ok: false, reason: why }
      }
      if (missionStatus.value === 'running' || missionStatus.value === 'completed') break
      await new Promise((resolve) => setTimeout(resolve, CONFIRM_RUNNING_GAP_MS))
    }
    startStatusPolling()
    if (missionStatus.value !== 'running' && missionStatus.value !== 'completed') {
      // Nothing the backend said confirms a run, so nothing is announced as one.
      lastError.value = 'The backend has not reported this mission as running.'
      return { ok: false, reason: lastError.value }
    }
    return { ok: true, reason: null }
  }

  const pauseCurrentMission = async () => {
    if (!currentMission.value) return false
    lastError.value = null
    try {
      await apiService.post(`/api/v2/missions/${currentMission.value.id}/pause`, {})
      missionStatus.value = 'paused'
      return true
    } catch (error) {
      lastError.value = failureMessage(error, 'Mission not paused')
      return false
    }
  }

  /**
   * Resume. The backend continues at the saved waypoint with the blade off, after
   * checking the transit leg (see utils/missionText.ts). The caller must have asked
   * the operator first (see MissionPlannerView.resumeMission); a refusal comes back
   * as a 409 `detail` ("Cannot resume: ...") and is shown as lastError.
   */
  const resumeCurrentMission = async () => {
    if (!currentMission.value) return false
    lastError.value = null
    if (resumeRefusal.value) {
      lastError.value = resumeRefusal.value
      return false
    }
    try {
      await apiService.post(`/api/v2/missions/${currentMission.value.id}/resume`, {})
    } catch (error) {
      lastError.value = failureMessage(error, 'Mission not resumed')
      return false
    }
    sawEstopWhileRunning.value = false
    missionStatus.value = 'running'
    startStatusPolling()
    return true
  }

  const abortCurrentMission = async () => {
    if (!currentMission.value) return false
    lastError.value = null
    try {
      await apiService.post(`/api/v2/missions/${currentMission.value.id}/abort`, {})
      missionStatus.value = 'aborted'
      stopStatusPolling()
      currentMission.value = null
      return true
    } catch (error) {
      lastError.value = failureMessage(error, 'Mission not aborted')
      return false
    }
  }

  return {
    waypoints,
    currentMission,
    missionStatus,
    progress,
    waypointIndex,
    missions,
    statuses,
    loading,
    loadError,
    lastError,
    startRefusal,
    resumeRefusal,
    currentReason,
    currentHold,
    pausedByEstop,
    addWaypoint,
    removeWaypoint,
    updateWaypoint,
    reorderWaypoints,
    removeLastWaypoint,
    clearWaypoints,
    loadMissions,
    selectMission,
    createMission,
    startCurrentMission,
    pauseCurrentMission,
    resumeCurrentMission,
    abortCurrentMission,
    stopStatusPolling,
  }
})
