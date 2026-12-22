<template>
  <section class="t-panel detectors" aria-labelledby="detectors-title" data-testid="detectors-card">
    <header class="t-panel__head">
      <h3 id="detectors-title" class="t-panel__title">Object detectors</h3>
    </header>
    <div class="t-panel__body">
      <p class="t-muted t-small t-text">
        Advisory: nothing here stops the mower. Each detector looks through a different camera with a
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
// Read only. The backend does not say whether a frame was dark, so zero detections is shown as
// what it is: no detections, neither healthy nor broken.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useApiService } from '@/services/api'
import { useWebSocket } from '@/services/websocket'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import type { Tone } from '@/utils/controllerView'

export interface HailoEntry {
  id: 'hailo'
  online: boolean
  state: string | null
  model: string | null
  hardware_available: boolean
  error: string | null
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
  detections: Array<{ class_id: number; score: number }>
  accepted?: number
  rejected?: number
  infer_ms?: number | null
  last_rejection?: string | null
  detail?: string | null
}
type Entry = HailoEntry | AltaEntry

const URL = '/api/v2/ai/detectors'
const TOPIC = 'telemetry.detections'
const POLL_MS = 3000
/** A Hailo frame older than this is not "now": the camera service analyses ~25 frames a second. */
const HAILO_STALE_S = 2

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
    readAt.value = Date.now()
    error.value = null
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the detectors')
  }
}

// The Alta's entry also arrives on the WebSocket at 5 Hz: it replaces that entry only.
function onDetections(data: unknown) {
  if (!detectors.value || !isEntry(data) || data.id !== 'alta_npu') return
  detectors.value = detectors.value.map((d) => (d.id === 'alta_npu' ? data : d))
  readAt.value = Date.now()
}

const readAgeText = computed(() => (readAt.value === null ? 'never read' : formatAge(nowMs.value - readAt.value)))

function count(n: number): string {
  return n === 1 ? '1 detection' : `${n} detections`
}
const ZERO_NOTE =
  'No detections. The backend does not say whether the frame was dark (a black frame at night gives none), so this is neither a healthy nor a broken reading.'

function hailoRow(d: HailoEntry): Row {
  const age = d.frame?.age_s
  const simulated = d.frame?.source === 'simulation'
  let badge: Row['badge']
  if (!d.online) {
    badge = { tone: 'warn', text: d.state ? `Offline: ${d.state}` : 'Offline', stale: false }
  } else if (!d.frame) {
    badge = { tone: 'unknown', text: 'No frame yet', stale: false }
  } else if (simulated) {
    badge = { tone: 'sim', text: 'Simulated', stale: false }
  } else if (typeof age === 'number' && age > HAILO_STALE_S) {
    badge = { tone: 'warn', text: 'Stale', stale: true }
  } else {
    badge = { tone: 'ok', text: 'Online', stale: false }
  }
  const facts: Row['facts'] = [
    { key: 'model', label: 'Model', value: d.model ?? 'not reported' },
    { key: 'hardware', label: 'Hailo', value: d.hardware_available ? 'Present' : 'Not present' },
  ]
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
  const shown = d.detections.length
    ? `${count(d.detections.length)}: ${d.detections
        .slice(0, 8)
        .map((o) => `${o.class ?? 'unknown'} ${typeof o.confidence === 'number' ? Math.round(o.confidence * 100) + ' %' : ''}`.trim())
        .join(', ')}`
    : d.frame
      ? '0 detections'
      : 'not reported'
  facts.push({ key: 'count', label: 'Now', value: shown })
  const notes = [d.error, d.detections_error].filter(Boolean)
  if (d.online && d.frame && !d.detections.length && !simulated) notes.push(ZERO_NOTE)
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
  const facts: Row['facts'] = [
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
        ? `${count(d.detections.length)}${d.detections.length ? ': ' + d.detections.slice(0, 8).map((o) => `class ${o.class_id} ${o.score} %`).join(', ') : ''}`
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
    what: "Reads the Pi Camera v2 stream (SSDLite MobileDet) on the Libre Alta's NPU, sent over the Ethernet link.",
    badge,
    facts,
    note: notes.length ? notes.join(' ') : null,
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
    d.id === 'hailo' ? hailoRow(d as HailoEntry) : d.id === 'alta_npu' ? altaRow(d as AltaEntry) : otherRow(d)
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
