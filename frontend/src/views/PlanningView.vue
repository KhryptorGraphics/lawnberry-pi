<template>
  <div class="planning-view">
    <header class="page-header">
      <h1>Mow Planning</h1>
      <p class="text-muted">Start and track mowing jobs, and pick zones to mow.</p>
    </header>

    <!-- Quick Start Actions -->
    <div class="quick-actions">
      <button
        class="btn btn-primary quick-btn"
        :disabled="busy || !!startRefusal"
        :aria-describedby="startRefusal ? 'quick-why' : undefined"
        data-testid="quick-mow"
        @click="startQuickMow"
      >
        Quick Mow
      </button>
      <button class="btn btn-info quick-btn" @click="activeTab = 'zones'">
        Manage Zones
      </button>
    </div>
    <p
      v-if="startRefusal"
      id="quick-why"
      class="start-why"
      data-testid="quick-why"
    >
      {{ startRefusal }}
    </p>

    <!-- Planning Tabs -->
    <div class="planning-tabs" role="tablist" aria-label="Planning sections">
      <button
        v-for="tab in tabs"
        :id="`tab-${tab.id}`"
        :key="tab.id"
        role="tab"
        :aria-selected="activeTab === tab.id"
        :class="{ active: activeTab === tab.id }"
        class="tab-button"
        @click="activeTab = tab.id"
      >
        {{ tab.label }}
      </button>
    </div>

    <!-- Current Jobs -->
    <div
      v-if="activeTab === 'current'"
      class="tab-content"
      role="tabpanel"
      aria-labelledby="tab-current"
    >
      <JobsCard
        :jobs="jobs"
        :busy="busy"
        :loaded="jobsLoaded"
        :error="jobsError"
        :state-note="stateNote"
        :start-refusal="startRefusal"
        :resume-refusal="resumeRefusal"
        :estop-latched="tractor.estopLatched"
        :format-job-status="formatJobStatus"
        :format-date-time="formatDateTime"
        @refresh="refreshJobs"
        @start="startJob"
        @pause="pauseJob"
        @resume="resumeJob"
        @stop="stopJob"
        @delete="deleteJob"
      />
    </div>

    <!-- Scheduling -->
    <div
      v-if="activeTab === 'schedule'"
      class="tab-content"
      role="tabpanel"
      aria-labelledby="tab-schedule"
    >
      <SchedulesCard
        :weather="currentWeather"
        :advice="advice"
        :weather-error="weatherError"
        :temperature-unit="temperatureUnit"
        :weather-temperature-display="weatherTemperatureDisplay"
      />
    </div>

    <!-- Zone Management -->
    <div
      v-if="activeTab === 'zones'"
      class="tab-content"
      role="tabpanel"
      aria-labelledby="tab-zones"
    >
      <ZonesCard
        :zones="zones"
        :busy="busy"
        :selected-zone-id="selectedZone?.id ?? null"
        :area-unit="areaUnit"
        :cutting-height-unit="cuttingHeightUnit"
        :format-priority="formatPriority"
        :format-area="formatArea"
        :format-cutting-height="formatCuttingHeight"
        :format-relative-time="formatRelativeTime"
        @add="openZoneModal"
        @select="selectZone"
        @mow="mowZone"
        @edit="editZone"
        @go-maps="goToMaps"
      />
    </div>

    <!-- Patterns -->
    <div
      v-if="activeTab === 'patterns'"
      class="tab-content"
      role="tabpanel"
      aria-labelledby="tab-patterns"
    >
      <PatternsCard />
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { storeToRefs } from 'pinia'
import { useApiService, startAutonomous, getNavigationStatus } from '@/services/api'
import { useWebSocket } from '@/services/websocket'
import { usePreferencesStore } from '@/stores/preferences'
import { useMapStore } from '@/stores/map'
import type { Zone } from '@/stores/map'
import { useConfirmStore } from '@/stores/confirm'
import { useToastStore } from '@/stores/toast'
import { useTractorStore } from '@/stores/tractor'
import { ENGINE_NOT_RUNNING_REASON, ESTOP_LATCHED_REASON, FAILED_WITHOUT_REASON } from '@/stores/mission'
import { failureMessage } from '@/utils/apiError'
import {
  RESUME_CONFIRM_BUTTON,
  RESUME_CONFIRM_CANCEL,
  RESUME_CONFIRM_TITLE,
  RESUME_DONE,
  resumeConfirmMessage,
} from '@/utils/missionText'
import type { AutonomyResult } from '@/types/control'
import { useRouter } from 'vue-router'
import JobsCard from '@/components/planning/JobsCard.vue'
import SchedulesCard from '@/components/planning/SchedulesCard.vue'
import ZonesCard from '@/components/planning/ZonesCard.vue'
import PatternsCard from '@/components/planning/PatternsCard.vue'

// Backend contract: GET/POST/DELETE /api/v2/planning/jobs and
// POST /api/v2/planning/jobs/{id}/{start,pause,resume,cancel}
// (backend/src/api/routers/planning.py). A job is {id, name, zones, schedule,
// priority, enabled, created_at}; `status`/`mission_id` appear only after a
// lifecycle action has run, so a fresh job has NO status ("scheduled").
// A lifecycle action answers HTTP 200 {job, autonomy}; a refused one carries
// autonomy.status === 'rejected' and autonomy.detail, and the job's own status
// is then written as if it ran: it is never trusted, the autonomy result is.
// `progress`/`estimated_remaining` come only from the `jobs.progress` WS topic.
interface MowJob {
  id: string
  name: string
  zones: string[]
  status?: 'scheduled' | 'running' | 'paused' | 'completed' | 'cancelled' | 'failed' | 'idle'
  mission_id?: string | null
  scheduled_start?: string
  progress?: number
  estimated_remaining?: number | null
}

interface ZoneCard {
  id: string
  name: string
  area_m2: number
  cutting_height: number | null
  priority: 'high' | 'medium' | 'low'
  last_mowed: string | null
}

const api = useApiService()
const router = useRouter()
const mapStore = useMapStore()
const confirmStore = useConfirmStore()
const toast = useToastStore()
const tractor = useTractorStore()
const { connect, subscribe } = useWebSocket()
const preferences = usePreferencesStore()

preferences.ensureInitialized()
const { unitSystem } = storeToRefs(preferences)

// State
const activeTab = ref('current')
const selectedZone = ref<ZoneCard | null>(null)
// Single flag guarding every mowing/job action below: this page can trigger
// real autonomous motion, so any concurrent action while one is already in
// flight is a double-submit risk, not just a UX nicety.
const busy = ref(false)

// Tabs
const tabs = [
  { id: 'current', label: 'Current Jobs' },
  { id: 'schedule', label: 'Scheduling' },
  { id: 'zones', label: 'Zones' },
  { id: 'patterns', label: 'Patterns' },
]

// Data: everything below is what the backend returned, or nothing.
// The job record's `status` is not a state: the backend writes "running" when a
// start is refused and never moves a job to paused, failed or completed. What
// the mower is actually doing comes from GET /navigation/status, and a job is
// running or paused only if that mission is the job's own.
const rawJobs = ref<MowJob[]>([])
const nav = ref<{ active: boolean; mission_id: string | null; mission_status: string | null } | null>(null)
const stateNote = ref<string | null>(null)
const progress = ref<Record<string, { progress: number; remaining: number | null }>>({})
const jobsLoaded = ref(false)
const jobsError = ref<string | null>(null)

function liveStatus(job: MowJob): MowJob['status'] {
  if (job.status !== 'running' && job.status !== 'paused') return job.status
  if (!nav.value) return job.status // not readable: the stored status, and a note says so
  if (!nav.value.active || !job.mission_id || nav.value.mission_id !== job.mission_id) return 'idle'
  return nav.value.mission_status === 'paused' ? 'paused' : 'running'
}

const jobs = computed<MowJob[]>(() =>
  rawJobs.value.map((job) => {
    const status = liveStatus(job)
    const p = progress.value[job.name]
    return { ...job, status, ...(status === 'running' && p ? { progress: p.progress, estimated_remaining: p.remaining } : {}) }
  })
)

// Real mowing zones come from the saved map configuration (the polygon editor
// lives in the Maps view). Boundary is shown as the implicit full-yard zone
// when no explicit mowing zones are defined.
function polygonAreaM2(poly: Array<{ latitude: number; longitude: number }> | undefined): number {
  if (!poly || poly.length < 3) return 0
  const R = 6378137
  const lat0 = (poly[0].latitude * Math.PI) / 180
  const pts = poly.map((p) => ({
    x: ((p.longitude * Math.PI) / 180) * R * Math.cos(lat0),
    y: ((p.latitude * Math.PI) / 180) * R,
  }))
  let area = 0
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length
    area += pts[i].x * pts[j].y - pts[j].x * pts[i].y
  }
  return Math.abs(area) / 2
}

function priorityLabel(p: unknown): 'high' | 'medium' | 'low' {
  if (typeof p === 'number') return p >= 8 ? 'high' : p >= 4 ? 'medium' : 'low'
  const s = String(p ?? '').toLowerCase()
  return s === 'high' || s === 'low' ? s : 'medium'
}

function mapZoneToCard(z: Zone, defaultPriority: 'high' | 'medium' | 'low'): ZoneCard {
  return {
    id: z.id,
    name: z.name || z.id,
    area_m2: polygonAreaM2(z.polygon),
    cutting_height: null,
    priority: z.priority != null ? priorityLabel(z.priority) : defaultPriority,
    last_mowed: null,
  }
}

const zones = computed<ZoneCard[]>(() => {
  const cfg = mapStore.configuration
  if (!cfg) return []
  const mow = (cfg.mowing_zones || []).filter((z) => z.polygon?.length)
  if (mow.length) return mow.map((z) => mapZoneToCard(z, 'medium'))
  if (cfg.boundary_zone?.polygon?.length) return [mapZoneToCard(cfg.boundary_zone, 'high')]
  return []
})


const currentWeather = ref<{ temperature_c: number | null; humidity_percent: number | null } | null>(null)
const advice = ref<{ advice: string; reasons: string[] } | null>(null)
const weatherError = ref<string | null>(null)

const temperatureUnit = computed(() => (unitSystem.value === 'imperial' ? '°F' : '°C'))
const weatherTemperatureDisplay = computed(() => {
  const raw = Number(currentWeather.value?.temperature_c)
  if (currentWeather.value?.temperature_c == null || !Number.isFinite(raw)) {
    return '--'
  }
  const converted = unitSystem.value === 'imperial' ? (raw * 9) / 5 + 32 : raw
  const formatter = new Intl.NumberFormat(undefined, {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  })
  return formatter.format(converted)
})

const areaUnit = computed(() => (unitSystem.value === 'imperial' ? 'ft²' : 'm²'))
const cuttingHeightUnit = computed(() => (unitSystem.value === 'imperial' ? 'in' : 'mm'))

const formatArea = (value: unknown): string => {
  const numeric = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(numeric)) {
    return 'N/A'
  }
  const converted = unitSystem.value === 'imperial' ? numeric * 10.7639104167 : numeric
  const formatter = new Intl.NumberFormat(undefined, {
    minimumFractionDigits: converted >= 100 ? 0 : 1,
    maximumFractionDigits: converted >= 100 ? 0 : 1,
  })
  return formatter.format(converted)
}

const formatCuttingHeight = (value: unknown): string => {
  const numeric = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(numeric)) {
    return 'N/A'
  }
  if (unitSystem.value === 'imperial') {
    const inches = numeric * 0.0393700787
    const formatter = new Intl.NumberFormat(undefined, {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    })
    return formatter.format(inches)
  }
  const formatter = new Intl.NumberFormat(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  })
  return formatter.format(numeric)
}


// What stops a job from starting right now, as far as the tractor state shows it.
// The backend is the authority: a refused start answers HTTP 200 with
// autonomy.status 'rejected' and its sentence in `detail` (see refusalOf).
const startRefusal = computed<string | null>(() => {
  if (tractor.estopLatched === true) return ESTOP_LATCHED_REASON
  const s = tractor.state
  if (s && s.enabled && !s.engine_running) return ENGINE_NOT_RUNNING_REASON
  return null
})
const resumeRefusal = computed<string | null>(() =>
  tractor.estopLatched === true ? ESTOP_LATCHED_REASON : null
)

/** Ask the backend whether the run it just accepted is actually running. */
async function confirmRunning(): Promise<{ ok: boolean; reason: string | null }> {
  for (let i = 0; i < 3; i++) {
    try {
      const nav = await getNavigationStatus()
      if (nav.mission_status === 'running') return { ok: true, reason: null }
      if (nav.mission_status === 'failed') return { ok: false, reason: FAILED_WITHOUT_REASON }
    } catch {
      /* try again */
    }
    await new Promise((resolve) => setTimeout(resolve, 700))
  }
  return { ok: false, reason: 'The backend has not reported the run as running.' }
}

/** The refusal in an autonomy result, if any (HTTP 200 with status 'rejected'). */
function refusalOf(result: { autonomy?: AutonomyResult } | AutonomyResult | undefined): string | null {
  const a = (result && 'autonomy' in result ? result.autonomy : result) as AutonomyResult | undefined
  return a?.status === 'rejected' ? (a.detail ?? 'The mower refused.') : null
}

// Methods
async function startQuickMow() {
  if (busy.value) return
  if (startRefusal.value) {
    toast.show(startRefusal.value, 'error', 6000)
    return
  }
  busy.value = true
  try {
    // Begin an autonomous mowing run over all boundary zones immediately.
    const result = await startAutonomous()
    const refused = refusalOf(result)
    if (refused) {
      toast.show(`Not started: ${refused}`, 'error', 6000)
      return
    }
    const run = await confirmRunning()
    if (run.ok) toast.show('Autonomous mowing is running', 'success')
    else toast.show(`Not running: ${run.reason}`, 'error', 7000)
    await refreshJobs()
  } catch (error) {
    toast.show(failureMessage(error, 'Quick Mow not started'), 'error', 6000)
  } finally {
    busy.value = false
  }
}

async function refreshNav() {
  try {
    const status = await getNavigationStatus()
    nav.value = { active: !!status.active, mission_id: status.mission_id, mission_status: status.mission_status }
    stateNote.value = null
  } catch (error) {
    nav.value = null
    stateNote.value = `${failureMessage(error, 'Could not read what the mower is running')} Job statuses shown are the stored ones.`
  }
}

async function refreshJobs() {
  jobsError.value = null
  try {
    // Backend contract: GET /api/v2/planning/jobs -> plain list of jobs
    const response = await api.get<MowJob[] | { active?: MowJob[] }>('/api/v2/planning/jobs')
    rawJobs.value = Array.isArray(response.data) ? response.data : (response.data?.active || [])
  } catch (error) {
    jobsError.value = failureMessage(error, 'Could not load jobs')
  } finally {
    jobsLoaded.value = true
  }
  await refreshNav()
}

async function refreshWeather() {
  weatherError.value = null
  try {
    const [current, planning] = await Promise.all([
      api.get<{ temperature_c?: number | null; humidity_percent?: number | null }>('/api/v2/weather/current'),
      api.get<{ advice: string; reasons?: string[] }>('/api/v2/weather/planning-advice'),
    ])
    currentWeather.value = {
      temperature_c: current.data?.temperature_c ?? null,
      humidity_percent: current.data?.humidity_percent ?? null,
    }
    advice.value = planning.data?.advice
      ? { advice: planning.data.advice, reasons: planning.data.reasons ?? [] }
      : null
  } catch (error) {
    weatherError.value = failureMessage(error, 'Weather not available')
  }
}

async function startJob(job: MowJob) {
  if (busy.value) return
  if (startRefusal.value) {
    toast.show(startRefusal.value, 'error', 6000)
    return
  }
  busy.value = true
  try {
    const response = await api.post<{ job?: MowJob; autonomy?: AutonomyResult }>(
      `/api/v2/planning/jobs/${job.id}/start`
    )
    const refused = refusalOf(response.data)
    if (refused) {
      toast.show(`Job not started: ${refused}`, 'error', 6000)
      await refreshJobs() // the backend wrote "running" even though it refused
      return
    }
    const run = await confirmRunning()
    if (run.ok) toast.show('Job is running', 'success')
    else toast.show(`Job not running: ${run.reason}`, 'error', 7000)
    await refreshJobs()
  } catch (error) {
    toast.show(failureMessage(error, 'Job not started'), 'error', 6000)
  } finally {
    busy.value = false
  }
}

async function pauseJob(job: MowJob) {
  if (busy.value) return
  busy.value = true
  try {
    const response = await api.post<{ autonomy?: AutonomyResult }>(`/api/v2/planning/jobs/${job.id}/pause`)
    // autonomy.pause() answers 'idle' when it holds no mission, and 'paused' whatever happened inside.
    if (response.data?.autonomy?.status === 'paused') toast.show('Pause sent', 'success')
    else toast.show('Nothing was paused: the backend holds no running mission.', 'error', 6000)
    await refreshJobs()
  } catch (error) {
    toast.show(failureMessage(error, 'Job not paused'), 'error', 6000)
  } finally {
    busy.value = false
  }
}

async function resumeJob(job: MowJob) {
  if (busy.value) return
  // A resume drives the mower again: always ask first (wording: utils/missionText.ts).
  const ok = await confirmStore.ask({
    title: RESUME_CONFIRM_TITLE,
    message: resumeConfirmMessage('job'),
    confirmLabel: RESUME_CONFIRM_BUTTON,
    cancelLabel: RESUME_CONFIRM_CANCEL,
    danger: true,
  })
  if (!ok) return
  busy.value = true
  try {
    const response = await api.post<{ job?: MowJob; autonomy?: AutonomyResult }>(
      `/api/v2/planning/jobs/${job.id}/resume`
    )
    const refused = refusalOf(response.data)
    if (refused) {
      toast.show(`Job not resumed: ${refused}`, 'error', 6000)
      await refreshJobs()
      return
    }
    if (response.data?.autonomy?.status === 'running') toast.show(`Job ${RESUME_DONE}`, 'success')
    else toast.show('Nothing to resume: the backend holds no paused mission.', 'error', 6000)
    await refreshJobs()
  } catch (error) {
    toast.show(failureMessage(error, 'Job not resumed'), 'error', 6000)
  } finally {
    busy.value = false
  }
}

// Stops the run (POST .../cancel -> aborts the mission). Deleting the record
// does NOT stop a run, so a running job is never "cancelled" by deleting it.
async function stopJob(job: MowJob) {
  if (busy.value) return
  const ok = await confirmStore.ask({
    title: `Stop "${job.name}"?`,
    message: 'The mower stops this run and the mission is aborted. It cannot be resumed afterwards.',
    confirmLabel: 'Stop job',
    cancelLabel: 'Keep running',
    danger: true,
  })
  if (!ok) return
  busy.value = true
  try {
    await api.post(`/api/v2/planning/jobs/${job.id}/cancel`)
    toast.show('Job stopped', 'success')
    await refreshJobs()
  } catch (error) {
    toast.show(failureMessage(error, 'Job not stopped'), 'error', 7000)
  } finally {
    busy.value = false
  }
}

async function deleteJob(job: MowJob) {
  if (!(await confirmStore.ask({ message: `Delete job "${job.name}"? This removes the record only.`, confirmLabel: 'Delete job', cancelLabel: 'Keep it' }))) return
  if (busy.value) return
  busy.value = true
  try {
    await api.delete(`/api/v2/planning/jobs/${job.id}`)
    rawJobs.value = rawJobs.value.filter((j) => j.id !== job.id)
    toast.show('Job deleted', 'success')
  } catch (error) {
    toast.show(failureMessage(error, 'Job not deleted'), 'error', 6000)
  } finally {
    busy.value = false
  }
}

function selectZone(zone: ZoneCard) {
  selectedZone.value = selectedZone.value?.id === zone.id ? null : zone
}

async function mowZone(zone: ZoneCard) {
  if (busy.value) return
  if (startRefusal.value) {
    toast.show(startRefusal.value, 'error', 6000)
    return
  }
  busy.value = true
  try {
    // Create the job on the backend, then start it through the one lifecycle route.
    const created = await api.post<MowJob>('/api/v2/planning/jobs', {
      name: `${zone.name} - Quick Mow`,
      zones: [zone.id],
    })
    const response = await api.post<{ job?: MowJob; autonomy?: AutonomyResult }>(
      `/api/v2/planning/jobs/${created.data.id}/start`
    )
    const refused = refusalOf(response.data)
    if (refused) {
      toast.show(`${zone.name} not started: ${refused}`, 'error', 6000)
    } else {
      const run = await confirmRunning()
      if (run.ok) toast.show(`Mowing ${zone.name}`, 'success')
      else toast.show(`${zone.name} is not running: ${run.reason}`, 'error', 7000)
    }
    await refreshJobs()
  } catch (error) {
    toast.show(failureMessage(error, `${zone.name} not started`), 'error', 6000)
  } finally {
    busy.value = false
  }
}

function goToMaps() {
  router.push('/maps')
}

function openZoneModal() {
  // Zone geometry is drawn/edited in the Maps view (the polygon editor).
  toast.show('Opening the map editor to add a zone…', 'info')
  goToMaps()
}

function editZone(_zone: ZoneCard) {
  toast.show('Opening the map editor to edit zones…', 'info')
  goToMaps()
}

function formatJobStatus(status: string | undefined): string {
  const statusMap = {
    scheduled: 'Scheduled',
    running: 'Running',
    paused: 'Paused',
    completed: 'Completed',
    cancelled: 'Cancelled',
    failed: 'Failed',
    idle: 'Not running'
  }
  // A job with no status yet (real backend, before any lifecycle action has
  // run — see MowJob's status comment) is effectively still "scheduled".
  if (!status) return statusMap.scheduled
  return statusMap[status as keyof typeof statusMap] || status
}

function formatPriority(priority: string): string {
  return priority.charAt(0).toUpperCase() + priority.slice(1)
}

function formatDateTime(dateString: string): string {
  try {
    return new Date(dateString).toLocaleString()
  } catch {
    return dateString
  }
}

function formatRelativeTime(dateString: string | null | undefined): string {
  if (!dateString) return 'Never'
  try {
    const date = new Date(dateString)
    const now = new Date()
    const diffMs = now.getTime() - date.getTime()
    const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24))

    if (diffDays === 0) return 'Today'
    if (diffDays === 1) return 'Yesterday'
    if (diffDays < 7) return `${diffDays} days ago`
    if (diffDays < 30) return `${Math.floor(diffDays / 7)} weeks ago`
    return `${Math.floor(diffDays / 30)} months ago`
  } catch {
    return 'Unknown'
  }
}


let unsubscribers: Array<() => void> = []

onMounted(async () => {
  await connect()

  // Load real mowing zones from the saved map configuration (best-effort).
  try {
    await mapStore.loadConfiguration()
  } catch {
    /* zones tab will show an empty state */
  }
  void tractor.fetchState().catch(() => undefined)

  // Job progress from the live mission (the mission name, not the job id).
  unsubscribers.push(
    subscribe('jobs.progress', (data) => {
      progress.value = {
        ...progress.value,
        [data.current_job]: { progress: data.progress_percent, remaining: data.remaining_time_min || null },
      }
    }),
    subscribe('telemetry.weather', (data) => {
      currentWeather.value = {
        temperature_c: data.temperature_c ?? currentWeather.value?.temperature_c ?? null,
        humidity_percent: data.humidity_percent ?? currentWeather.value?.humidity_percent ?? null,
      }
    })
  )

  await Promise.all([refreshJobs(), refreshWeather()])
  // An E-stop parks a running mission as paused; the page learns it from here, not from the job record.
  navPoll = setInterval(() => void refreshNav(), 3000)
})

let navPoll: ReturnType<typeof setInterval> | null = null

onBeforeUnmount(() => {
  if (navPoll) clearInterval(navPoll)
  unsubscribers.forEach((off) => off())
  unsubscribers = []
})
</script>

<style scoped>
.planning-view {
  padding: 0;
  min-width: 0;
}

.page-header {
  margin-bottom: var(--space-md);
}

.page-header h1 {
  margin-bottom: var(--space-xs);
}

.page-header p {
  margin: 0;
}

.quick-actions {
  display: flex;
  gap: var(--space-md);
  margin-bottom: var(--space-md);
  flex-wrap: wrap;
}

.quick-btn {
  padding: 1rem 1.5rem;
  font-size: 1.1rem;
  border-radius: var(--radius-lg);
}

.start-why {
  margin: 0 0 var(--space-md);
  padding: var(--space-sm) var(--space-md);
  border: 1px solid var(--warning);
  border-radius: var(--radius-sm);
  background: rgb(var(--amber-rgb) / 0.12);
  font-size: var(--text-label);
  overflow-wrap: anywhere;
}

.planning-tabs {
  display: flex;
  border-bottom: 2px solid var(--primary-dark);
  margin-bottom: var(--space-lg);
  overflow-x: auto;
}

.tab-button {
  background: none;
  border: none;
  padding: 0 var(--space-lg);
  min-height: var(--touch-min);
  color: var(--text-color);
  font-weight: 500;
  cursor: pointer;
  border-bottom: 3px solid transparent;
  transition: all var(--dur-base) ease;
  white-space: nowrap;
}

.tab-button:hover {
  background-color: var(--primary-dark);
  color: var(--primary-light);
}

.tab-button.active {
  border-bottom-color: var(--accent-green);
  color: var(--accent-green);
  background-color: var(--primary-dark);
}

/* Button primitives; the planning cards carry their own copies (Vue scoped CSS
 * doesn't reach into child components). */
.btn {
  padding: 0.75rem 1.5rem;
  border: none;
  border-radius: var(--radius-sm);
  font-weight: 500;
  cursor: pointer;
  transition: all var(--dur-base) ease;
}

.btn-primary {
  background: var(--accent-green);
  color: var(--primary-dark);
}

.btn-info {
  background: var(--info);
  color: var(--text-on-accent);
}

.btn:hover:not(:disabled) {
  transform: translateY(-2px);
}

.btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

@media (max-width: 768px) {
  .quick-actions .btn {
    flex: 1 1 100%;
    margin-bottom: 0;
  }

  .tab-button {
    padding: 0 var(--space-md);
  }
}
</style>
