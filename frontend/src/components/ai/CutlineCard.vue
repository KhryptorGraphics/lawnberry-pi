<template>
  <section class="t-panel cutline" aria-labelledby="cutline-title" data-testid="cutline-card">
    <header class="t-panel__head">
      <h3 id="cutline-title" class="t-panel__title">Cut line</h3>
      <StatusBadge
        v-if="entry"
        :tone="badge.tone"
        :text="badge.text"
        :stale="badge.stale"
        prefix="Cut line"
        data-testid="cutline-badge"
      />
    </header>
    <div class="t-panel__body">
      <p class="t-muted t-small t-text">
        Advisory. The Alta's NPU sorts the Pi camera's frame into cut grass, uncut grass and
        everything else; the Pi fits the line between the first two. Nothing that moves the mower
        reads it.
      </p>

      <div
        v-if="error"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="cutline-error"
      >
        <p class="t-alert__lead">{{ error }}</p>
        <p v-if="entry" class="t-text">What is shown is the last reading, {{ readAgeText }} old.</p>
        <button
          type="button"
          class="t-btn"
          data-testid="cutline-retry"
          @click="load"
        >
          Retry
        </button>
      </div>
      <div v-else-if="!entry" class="t-skeleton" role="status">
        <span class="visually-hidden">Reading the cut line…</span>
      </div>

      <template v-if="entry">
        <div class="cutline-layout">
          <figure v-if="grid" class="cutline-figure">
            <canvas
              ref="canvas"
              :width="CANVAS_SIZE"
              :height="CANVAS_SIZE"
              role="img"
              :aria-label="pictureLabel"
              data-testid="cutline-grid"
            />
            <figcaption class="t-muted t-small">
              <span class="swatch" :style="{ background: COLORS[0] }" /> cut
              <span class="swatch" :style="{ background: COLORS[1] }" /> uncut
              <span class="swatch" :style="{ background: COLORS[2] }" /> not grass;
              paler cells are less certain.
            </figcaption>
          </figure>
          <dl class="t-kv">
            <template v-for="row in facts" :key="row.key">
              <dt>{{ row.label }}</dt>
              <dd :data-testid="`cutline-${row.key}`">{{ row.value }}</dd>
            </template>
          </dl>
        </div>
        <p v-if="note" class="t-text" data-testid="cutline-note">{{ note }}</p>
      </template>
    </div>
  </section>
</template>

<script setup lang="ts">
// Ground truth: backend/src/services/cutline_service.py (GET /api/v2/ai/cutline, and the
// `alta_cutline` entry of the telemetry.detections topic, 5 Hz). Read only, advisory.
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { useApiService } from '@/services/api'
import { useWebSocket } from '@/services/websocket'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import type { Tone } from '@/utils/controllerView'

export interface CutlineBoundary {
  uncut_side: 'left' | 'right'
  top: [number, number]
  bottom: [number, number]
  x_at_frame_bottom: number
  slope: number
  rows_used: number
  rows_with_candidates: number
  residual_cells: number
  side_agreement: number | null
}
export interface CutlineGround {
  look_ahead_m: number
  lateral_m: number
  heading_deg: number
  near: [number, number]
  far: [number, number]
}
export interface CutlineEntry {
  id: 'alta_cutline'
  online: boolean
  delegate: string | null
  age_ms: number | null
  trained: boolean | null
  model_id: string | null
  infer_ms: number | null
  grid: [number, number] | null
  cells: string
  shares: { cut: number; uncut: number; not_grass: number } | null
  boundary: CutlineBoundary | null
  boundary_detail: string
  ground: CutlineGround | null
  ground_detail: string
  accepted?: number
  rejected?: number
  last_rejection?: string | null
  detail?: string | null
}

const URL = '/api/v2/ai/cutline'
const TOPIC = 'telemetry.detections'
const POLL_MS = 3000
const CANVAS_SIZE = 240
// cut, uncut, not grass; the line is drawn in the theme's warning colour.
const COLORS = ['#b5e48c', '#2d6a4f', '#8d99ae']
const LINE_COLOR = '#ffc107'
const LEVEL_ALPHA = [0.25, 0.5, 0.75, 1]

const api = useApiService()
const ws = useWebSocket('telemetry')
const entry = ref<CutlineEntry | null>(null)
const error = ref<string | null>(null)
const readAt = ref<number | null>(null)
const nowMs = ref(Date.now())
const canvas = ref<HTMLCanvasElement | null>(null)

function isCutline(v: unknown): v is CutlineEntry {
  return !!v && typeof v === 'object' && 'id' in v && v.id === 'alta_cutline'
}

async function load() {
  nowMs.value = Date.now()
  try {
    const body = (await api.get(URL)).data
    if (!isCutline(body)) {
      error.value = 'The mower answered, but not with a cut-line report.'
      return
    }
    entry.value = body
    readAt.value = Date.now()
    error.value = null
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the cut line')
  }
}

function onDetections(data: unknown) {
  if (!data || typeof data !== 'object' || !('alta_cutline' in data)) return
  const next = data.alta_cutline
  if (!isCutline(next)) return
  entry.value = next
  readAt.value = Date.now()
}

const readAgeText = computed(() => (readAt.value === null ? 'never read' : formatAge(nowMs.value - readAt.value)))
const grid = computed(() => (entry.value?.grid && entry.value.cells ? entry.value.grid : null))

const badge = computed<{ tone: Tone; text: string; stale: boolean }>(() => {
  const d = entry.value
  if (!d) return { tone: 'unknown', text: 'Unknown', stale: false }
  if (d.online) {
    return d.trained ? { tone: 'ok', text: 'Online', stale: false } : { tone: 'warn', text: 'Untrained model', stale: false }
  }
  if (d.age_ms === null || d.age_ms === undefined) return { tone: 'unknown', text: 'Never reported', stale: false }
  return { tone: 'warn', text: 'Offline: last frame is old', stale: true }
})

function pct(v: number): string {
  return `${Math.round(v * 100)} %`
}

const facts = computed(() => {
  const d = entry.value
  if (!d) return []
  const rows: Array<{ key: string; label: string; value: string }> = [
    { key: 'delegate', label: 'Runs on', value: d.delegate === 'npu' ? 'NPU' : d.delegate === 'cpu' ? 'CPU' : 'not reported' },
    {
      key: 'age',
      label: 'Newest frame',
      value: typeof d.age_ms === 'number' ? `${d.age_ms < 1000 ? `${d.age_ms} ms` : formatAge(d.age_ms)} old` : 'none received',
    },
    {
      key: 'model',
      label: 'Model',
      value: d.model_id ? `${d.model_id} (${d.trained ? 'trained' : 'untrained'})` : 'not reported',
    },
  ]
  if (typeof d.infer_ms === 'number') rows.push({ key: 'infer', label: 'Inference', value: `${d.infer_ms} ms` })
  rows.push({
    key: 'shares',
    label: 'Frame',
    value: d.shares
      ? `cut ${pct(d.shares.cut)} · uncut ${pct(d.shares.uncut)} · not grass ${pct(d.shares.not_grass)}`
      : 'none shown while offline',
  })
  const b = d.boundary
  rows.push({
    key: 'line',
    label: 'Line',
    value: b
      ? `uncut grass on the ${b.uncut_side}; ${pct(b.x_at_frame_bottom)} across at the frame's bottom (${b.rows_used} rows, ${b.residual_cells.toFixed(2)} cells off)`
      : d.boundary_detail,
  })
  const g = d.ground
  rows.push({
    key: 'ground',
    label: 'On the ground',
    value: g
      ? `${Math.abs(g.lateral_m).toFixed(2)} m ${g.lateral_m >= 0 ? 'left' : 'right'} at ${g.look_ahead_m.toFixed(1)} m ahead, heading ${g.heading_deg.toFixed(1)}°`
      : d.ground_detail,
  })
  if (typeof d.accepted === 'number') {
    rows.push({ key: 'link', label: 'Link', value: `${d.accepted} frames accepted, ${d.rejected ?? 0} rejected` })
  }
  return rows
})

const note = computed(() => {
  const d = entry.value
  if (!d) return null
  const parts = [d.detail, d.last_rejection ? `Last rejection: ${d.last_rejection}` : null]
  if (d.online && d.trained === false) {
    parts.push('The model on the Alta is untrained: its cells only show that the path works, not where the grass is cut.')
  }
  return parts.filter(Boolean).join(' ') || null
})

const pictureLabel = computed(() => {
  const d = entry.value
  if (!d?.shares) return 'Cut-line grid: none'
  const line = d.boundary ? `, line with uncut grass on the ${d.boundary.uncut_side}` : ', no line'
  return `Cut-line grid: cut ${pct(d.shares.cut)}, uncut ${pct(d.shares.uncut)}, not grass ${pct(d.shares.not_grass)}${line}`
})

function draw() {
  const d = entry.value
  const el = canvas.value
  if (!d || !el || !d.grid) return
  const ctx = el.getContext('2d')
  if (!ctx) return
  const [rows, cols] = d.grid
  const cw = CANVAS_SIZE / cols
  const ch = CANVAS_SIZE / rows
  ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
  for (let i = 0; i < Math.min(d.cells.length, rows * cols); i++) {
    const value = parseInt(d.cells[i], 16)
    if (Number.isNaN(value)) continue
    const code = value & 3
    if (code > 2) continue
    ctx.globalAlpha = LEVEL_ALPHA[value >> 2]
    ctx.fillStyle = COLORS[code]
    ctx.fillRect((i % cols) * cw, Math.floor(i / cols) * ch, cw, ch)
  }
  ctx.globalAlpha = 1
  if (d.boundary) {
    ctx.strokeStyle = LINE_COLOR
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.moveTo(d.boundary.top[0] * CANVAS_SIZE, d.boundary.top[1] * CANVAS_SIZE)
    ctx.lineTo(d.boundary.bottom[0] * CANVAS_SIZE, d.boundary.bottom[1] * CANVAS_SIZE)
    ctx.stroke()
  }
}

watch(entry, async () => {
  await nextTick()
  draw()
})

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
.cutline-layout {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-md);
  align-items: flex-start;
}
.cutline-figure {
  margin: 0;
}
.cutline-figure canvas {
  display: block;
  width: 240px;
  height: 240px;
  border: 1px solid rgb(var(--cyan-rgb) / 0.25);
  border-radius: var(--radius-md);
}
.swatch {
  display: inline-block;
  width: 0.8em;
  height: 0.8em;
  border-radius: 2px;
  vertical-align: middle;
}
</style>
