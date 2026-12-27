<template>
  <section class="t-panel detectors" aria-labelledby="detectors-title" data-testid="detectors-card">
    <header class="t-panel__head">
      <h3 id="detectors-title" class="t-panel__title">Object detectors</h3>
    </header>
    <div class="t-panel__body">
      <p class="t-muted t-small t-text">
        Detectors are advisory; the {{ gpuName }} stereo obstacle guard can slow/hold autonomous
        navigation (not the safety stop). Each detector looks through a different camera with a
        different model, so their counts are not comparable.
      </p>

      <div
        v-if="error"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="detectors-error"
      >
        <p class="t-alert__lead">{{ error }}</p>
        <p v-if="detectors" class="t-text">What is shown is the last reading, {{ readAgeText }} old.</p>
        <button
          type="button"
          class="t-btn"
          data-testid="detectors-retry"
          @click="load"
        >
          Retry
        </button>
      </div>
      <div v-else-if="!detectors" class="t-skeleton" role="status">
        <span class="visually-hidden">Reading the detectors…</span>
      </div>

      <template v-if="detectors">
        <section
          v-for="d in rows"
          :key="d.id"
          class="t-sub"
          :aria-labelledby="`det-${d.id}-title`"
          :data-testid="`detector-${d.id}`"
        >
          <div class="det-head">
            <h4 :id="`det-${d.id}-title`" class="t-sub__title">{{ d.title }}</h4>
            <StatusBadge
              :tone="d.badge.tone"
              :text="d.badge.text"
              :stale="d.badge.stale"
              :prefix="d.title"
              :data-testid="`detector-${d.id}-badge`"
            />
          </div>
          <p class="t-muted t-small t-text" :data-testid="`detector-${d.id}-what`">{{ d.what }}</p>
          <dl class="t-kv">
            <template v-for="row in d.facts" :key="row.label">
              <dt>{{ row.label }}</dt>
              <dd :data-testid="`detector-${d.id}-${row.key}`">{{ row.value }}</dd>
            </template>
          </dl>
          <p v-if="d.note" class="t-text" :data-testid="`detector-${d.id}-note`">{{ d.note }}</p>
        </section>
      </template>
      <p v-if="detectors && rows.length === 0" class="t-text" data-testid="detectors-none">
        The backend reported no detectors.
      </p>
    </div>
  </section>
</template>

<script setup lang="ts">
// Ground truth: backend/src/api/routers/ai_control.py (GET /api/v2/ai/detectors),
// services/hailo_detections.py (hailo_detector_entry) and services/peer_detector_service.py
// (PeerDetectorService.status, also the body of the telemetry.detections topic, 5 Hz).
// Read only. Zero detections is shown as what it is: no detections, neither healthy nor broken.
// Only the Hailo refuses a picture with nothing to see (yard_perception/blind.py); for the Alta
// the backend does not say whether a frame was dark.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useApiService } from '@/services/api'
import { useWebSocket } from '@/services/websocket'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import { DEFAULT_GPU_HOST_NAME, gpuHostName } from '@/utils/gpuHost'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import type { Tone } from '@/utils/controllerView'

export interface HailoEntry {
  id: 'hailo'
  online: boolean
  state: string | null
  model: string | null
  hardware_available: boolean
  error: string | null
  /** Whether the detector is looking now, judged by the newest frame its model processed.
   * `state` above is only what the camera service says of it, which a hung detector leaves active. */
  detector: { state: 'live' | 'stale' | 'down' | 'off'; age_s: number | null }
  frame: {
    frame_id?: string | null
    age_s?: number | null
    width?: number | null
    height?: number | null
    source?: string | null
  } | null
  detections: Array<{ class: string | null; confidence: number | null }>
  detections_error?: string | null
}
export interface AltaEntry {
  id: 'alta_npu'
  online: boolean
  delegate: string | null
  age_ms: number | null
  detections: Array<{ class_id: number; class?: string | null; score: number }>
  /** Which model made the boxes and the list that names them; null: the Alta does not say. */
  model_id?: string | null
  class_list?: string | null
  accepted?: number
  rejected?: number
  infer_ms?: number | null
  last_rejection?: string | null
  detail?: string | null
}
export interface ThorObstacle {
  kind: 'obstacle'
  label: string | null
  score: number
  distance_m: number
  bearing_deg: number
  width_m: number
  height_m: number
}
/** The navigation-level vision guard's last verdict (backend/src/services/vision_obstacle_guard.py). */
export interface ThorGuard {
  enabled: boolean
  hold: boolean
  speed_cap_mps: number | null
  lever_cap: number | null
  reasons: string[]
  applies_to_manual: boolean
}
export interface ThorEntry {
  id: 'thor_stereo'
  online: boolean
  delegate: string | null
  age_ms: number | null
  frame_id: string | null
  boot_id: number | null
  seq: number | null
  model: string | null
  calibration_id: string | null
  depth_valid: boolean
  obstacles: ThorObstacle[]
  detections: Array<{ label: string; score: number; distance_m: number | null }>
  /** What the semantic detector did; unless live, an empty list says nothing. Null: not said. */
  detector?: { state: 'live' | 'stale' | 'down' | 'off'; reason: string | null } | null
  accepted?: number
  rejected?: number
  last_rejection?: string | null
  error?: string | null
  guard: ThorGuard | null
}
type Entry = HailoEntry | AltaEntry | ThorEntry

const URL = '/api/v2/ai/detectors'
const TOPIC = 'telemetry.detections'
const POLL_MS = 3000

interface Row {
  id: string
  title: string
  what: string
  badge: { tone: Tone; text: string; stale: boolean }
  facts: Array<{ key: string; label: string; value: string }>
  note: string | null
}

const api = useApiService()
const ws = useWebSocket('telemetry')
const detectors = ref<Entry[] | null>(null)
const gpuName = ref(DEFAULT_GPU_HOST_NAME)
const error = ref<string | null>(null)
const readAt = ref<number | null>(null)
const nowMs = ref(Date.now())

function isEntry(v: unknown): v is Entry {
  return !!v && typeof v === 'object' && typeof (v as { id?: unknown }).id === 'string'
}

async function load() {
  nowMs.value = Date.now()
  try {
    const body = (await api.get(URL)).data
    const list = body && typeof body === 'object' ? (body as { detectors?: unknown }).detectors : undefined
    if (!Array.isArray(list) || !list.every(isEntry)) {
      error.value = 'The mower answered, but not with a detector list.'
      return
    }
    detectors.value = list
    gpuName.value = gpuHostName(body, gpuName.value)
    readAt.value = Date.now()
    error.value = null
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the detectors')
  }
}

// The Alta's entry and the Thor's stereo entry arrive on the WebSocket at 5 Hz: one message
// carries both (the Alta's entry, with the Thor's nested under `thor_stereo`), so replacing
// them together is what keeps one card from showing fresh data beside a frozen one.
function onDetections(data: unknown) {
  if (!detectors.value || !isEntry(data)) return
  const incoming: Entry[] = []
  if (data.id === 'alta_npu') incoming.push(data)
  const thor = (data as unknown as Record<string, unknown>).thor_stereo
  if (isEntry(thor)) incoming.push(thor)
  if (incoming.length === 0) return
  detectors.value = detectors.value.map((d) => incoming.find((e) => e.id === d.id) ?? d)
  readAt.value = Date.now()
}

const readAgeText = computed(() => (readAt.value === null ? 'never read' : formatAge(nowMs.value - readAt.value)))

function count(n: number): string {
  return n === 1 ? '1 detection' : `${n} detections`
}
const ZERO_NOTE =
  'No detections. The backend does not say whether the frame was dark (a black frame at night gives none), so this is neither a healthy nor a broken reading.'
// A covered or dark lens makes the Hailo stale, with the reason in `error`: not this case.
const ZERO_NOTE_HAILO =
  'No detections. The picture does show something, but only a thing it finds proves that it recognises things: this is neither a healthy nor a broken reading.'

/** A reason of the vision guard as a sentence, without the guard's own prefixes (it opens with
 *  "thor stereo:", or with the GPU machine's name at a property that calls it otherwise). */
function plainReason(reason: string): string {
  const said = reason.replace(/^.*? stereo: (no verdict: )?/, '')
  return `${said.charAt(0).toUpperCase()}${said.slice(1)}${said.endsWith('.') ? '' : '.'}`
}

function hailoRow(d: HailoEntry): Row {
  const state = d.detector.state
  const live = state === 'live'
  // The frame's age says it in full; the detector's own stops at about a day.
  const age = d.frame?.age_s ?? d.detector.age_s
  const old = typeof age === 'number' ? `: last frame ${formatAge(age * 1000)} old` : ''
  const simulated = d.frame?.source === 'simulation'
  let badge: Row['badge']
  if (state === 'off') badge = { tone: 'unknown', text: 'Off', stale: false }
  else if (state === 'down') badge = { tone: 'warn', text: `Down${old}`, stale: false }
  else if (state === 'stale') badge = { tone: 'warn', text: `Stale${old}`, stale: true }
  else if (simulated) badge = { tone: 'sim', text: 'Simulated', stale: false }
  else badge = { tone: 'ok', text: 'Live', stale: false }
  const facts: Row['facts'] = [
    { key: 'model', label: 'Model', value: d.model ?? 'not reported' },
    { key: 'hardware', label: 'Hailo', value: d.hardware_available ? 'Present' : 'Not present' },
  ]
  // What the camera service says, where it explains why nothing is live; never its "active".
  if (!live && d.state && d.state !== 'active') {
    facts.push({ key: 'service', label: 'Camera service', value: d.state })
  }
  if (d.frame) {
    facts.push({
      key: 'age',
      label: 'Newest frame',
      value: typeof age === 'number' ? `${formatAge(age * 1000)} old` : 'age not reported',
    })
    if (d.frame.width && d.frame.height) {
      facts.push({ key: 'size', label: 'Frame size', value: `${d.frame.width} x ${d.frame.height}` })
    }
  }
  const shown = !d.frame
    ? 'not reported'
    : !live
      ? 'not known: the detector is not live'
      : d.detections.length
        ? `${count(d.detections.length)}: ${d.detections
            .slice(0, 8)
            .map((o) => `${o.class ?? 'unknown'} ${typeof o.confidence === 'number' ? Math.round(o.confidence * 100) + ' %' : ''}`.trim())
            .join(', ')}`
        : '0 detections'
  facts.push({ key: 'count', label: 'Now', value: shown })
  const notes = [d.error, d.detections_error].filter(Boolean)
  if (live && !d.detections.length && !simulated) notes.push(ZERO_NOTE_HAILO)
  return {
    id: 'hailo',
    title: 'Hailo',
    what: "Reads the USB stereo camera's left eye (YOLO26s) on the Pi's Hailo.",
    badge,
    facts,
    note: notes.length ? notes.join(' ') : null,
  }
}

function altaRow(d: AltaEntry): Row {
  const age = d.age_ms
  let badge: Row['badge']
  if (d.online) badge = { tone: 'ok', text: 'Online', stale: false }
  else if (age === null || age === undefined) badge = { tone: 'unknown', text: 'Never reported', stale: false }
  else badge = { tone: 'warn', text: 'Offline: last set is old', stale: true }
  const model = !d.model_id ? 'unknown model' : `${d.model_id} (${d.class_list ? `${d.class_list} names` : 'no names'})`
  const facts: Row['facts'] = [
    { key: 'model', label: 'Model', value: model },
    { key: 'delegate', label: 'Runs on', value: d.delegate === 'npu' ? 'NPU' : d.delegate === 'cpu' ? 'CPU' : 'not reported' },
    {
      key: 'age',
      label: 'Newest set',
      value: typeof age === 'number' ? `${age < 1000 ? `${age} ms` : formatAge(age)} old` : 'none received',
    },
    {
      key: 'count',
      label: 'Now',
      value: d.online
        ? `${count(d.detections.length)}${d.detections.length ? ': ' + d.detections.slice(0, 8).map((o) => `${o.class ?? `class ${o.class_id}`} ${o.score} %`).join(', ') : ''}`
        : 'none shown while offline',
    },
  ]
  if (typeof d.infer_ms === 'number') facts.push({ key: 'infer', label: 'Inference', value: `${d.infer_ms} ms` })
  if (typeof d.accepted === 'number') {
    facts.push({ key: 'link', label: 'Link', value: `${d.accepted} sets accepted, ${d.rejected ?? 0} rejected` })
  }
  const notes = [d.detail, d.last_rejection ? `Last rejection: ${d.last_rejection}` : null].filter(Boolean)
  if (d.online && !d.detections.length) notes.push(ZERO_NOTE)
  return {
    id: 'alta_npu',
    title: 'Alta NPU',
    what: "Reads the Pi Camera v2 stream on the Libre Alta's NPU, sent over the Ethernet link.",
    badge,
    facts,
    note: notes.length ? notes.join(' ') : null,
  }
}

function thorDetected(d: ThorEntry): string {
  const detector = d.detector
  if (!d.online) return 'not known'
  if (detector && detector.state !== 'live') {
    const state = { stale: 'Stale', down: 'Down', off: 'Off' }[detector.state]
    return `${state}: ${detector.reason ?? 'no reason given'}`
  }
  // A live detector's reason: why it runs on the processors and not on the graphics card.
  const where = detector?.reason ? ` (${detector.reason})` : ''
  if (!d.detections.length) return detector ? `0 detections${where}` : 'not reported'
  const seen = d.detections
    .slice(0, 8)
    .map((o) => `${o.label} ${Math.round(o.score * 100)} %${o.distance_m === null ? '' : ` at ${o.distance_m.toFixed(1)} m`}`)
    .join(', ')
  return `${count(d.detections.length)}: ${seen}${where}`
}

function thorRow(d: ThorEntry): Row {
  const age = d.age_ms
  let badge: Row['badge']
  if (d.online) badge = { tone: 'ok', text: 'Online', stale: false }
  else if (age === null || age === undefined) badge = { tone: 'unknown', text: 'Never reported', stale: false }
  else badge = { tone: 'warn', text: 'Offline: last result is old', stale: true }
  const nearest = d.obstacles.length ? d.obstacles[0] : null
  const reasons = d.guard?.enabled ? d.guard.reasons : []
  // Reasons with neither a hold nor a cap: the guard is saying why it has no verdict.
  const doubted = reasons.length > 0 && !d.guard?.hold && d.guard?.speed_cap_mps === null
  const facts: Row['facts'] = [
    { key: 'state', label: 'State', value: d.online ? 'Delivering results' : 'No fresh result' },
    {
      key: 'age',
      label: 'Newest result',
      value: typeof age === 'number' ? `${age < 1000 ? `${age} ms` : formatAge(age)} old` : 'none received',
    },
    {
      key: 'nearest',
      label: 'Nearest obstacle',
      // An empty list says nothing without a fresh result that has depth: never "clear" then.
      value: nearest
        ? `${nearest.distance_m.toFixed(2)} m at ${nearest.bearing_deg.toFixed(1)}°`
        : !d.online || !d.depth_valid
          ? 'not known'
          : doubted
            ? 'none reported'
            : 'none in the corridor',
    },
    { key: 'depth', label: 'Depth', value: d.depth_valid ? 'Valid grid' : 'No usable depth' },
    { key: 'detector', label: 'Detector', value: thorDetected(d) },
    { key: 'calibration', label: 'Calibration', value: d.calibration_id || 'not reported' },
  ]
  if (d.guard) {
    const guard = d.guard
    facts.push({
      key: 'guard',
      label: 'Vision guard',
      value: !guard.enabled
        ? 'off'
        : guard.hold
          ? 'holding'
          : guard.speed_cap_mps === null
            ? 'no verdict: the ToF guard alone decides'
            : `cap ${guard.speed_cap_mps.toFixed(2)} m/s`,
    })
  }
  if (reasons.length) {
    facts.push({ key: 'why', label: 'Why', value: reasons.map(plainReason).join(' ') })
  }
  if (typeof d.accepted === 'number') {
    facts.push({ key: 'link', label: 'Results', value: `${d.accepted} accepted, ${d.rejected ?? 0} rejected` })
  }
  const notes = [d.error, d.last_rejection ? `Last rejection: ${d.last_rejection}` : null].filter(Boolean)
  return {
    id: 'thor_stereo',
    title: `${gpuName.value} stereo (depth)`,
    what: `Computes metric depth from the USB stereo pair on the ${gpuName.value} and sends obstacles back over the Alta's relay.`,
    badge,
    facts,
    note: [
      ...notes,
      'Advisory to navigation: the vision guard can slow/hold autonomous motion; the safety stop is separate.',
    ].join(' '),
  }
}

function otherRow(d: Entry): Row {
  // A detector this page has no description for: only what the backend said, no claims.
  return {
    id: d.id,
    title: d.id,
    what: 'A detector this page has no description for.',
    badge: { tone: d.online ? 'ok' : 'warn', text: d.online ? 'Online' : 'Offline', stale: false },
    facts: [],
    note: null,
  }
}

const rows = computed<Row[]>(() =>
  (detectors.value ?? []).map((d) =>
    d.id === 'hailo'
      ? hailoRow(d as HailoEntry)
      : d.id === 'alta_npu'
        ? altaRow(d as AltaEntry)
        : d.id === 'thor_stereo'
          ? thorRow(d as ThorEntry)
          : otherRow(d)
  )
)

let timer: ReturnType<typeof setInterval> | null = null
let unsubscribe: (() => void) | null = null
onMounted(async () => {
  unsubscribe = ws.subscribe(TOPIC, onDetections)
  await load()
  timer = setInterval(load, POLL_MS)
})
onUnmounted(() => {
  if (timer) clearInterval(timer)
  unsubscribe?.()
})
</script>

<style scoped>
.det-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-sm);
}
</style>
