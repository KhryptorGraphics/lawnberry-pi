<template>
  <section class="t-panel imagery" aria-labelledby="imagery-title" data-testid="imagery-panel">
    <header class="t-panel__head">
      <h2 id="imagery-title" class="t-panel__title">Aerial imagery</h2>
    </header>
    <div class="t-panel__body">
      <p v-if="error" class="t-alert" data-tone="fault" role="alert" data-testid="imagery-error">
        {{ error }}
        <button type="button" class="t-btn" @click="refresh">Retry</button>
      </p>
      <p v-else-if="!status" class="t-muted t-text" role="status">Reading the imagery status…</p>

      <template v-if="status">
        <dl class="t-kv">
          <dt>Source</dt>
          <dd>{{ status.source.name }}</dd>
          <dt>Licence</dt>
          <dd>{{ status.source.licence }}</dd>
          <dt>Detail</dt>
          <dd>{{ status.source.ground_sample_m }} m per pixel ({{ status.source.ground_sample_note }}), {{ status.source.coverage }} only</dd>
          <dt>On this mower</dt>
          <dd data-testid="imagery-held">{{ heldText }}</dd>
        </dl>

        <p v-if="!status.regions.length" class="t-text" data-testid="imagery-empty">
          Until an area is downloaded the map shows the USGS national picture, which is about 2 m per pixel
          and blurs when you zoom in. Download the area you mow to get the sharp picture; it is fetched once
          and then served from the mower, with or without internet.
        </p>

        <!-- The buttons can be a screen below on a phone: start() scrolls this into view. -->
        <div ref="jobRef" class="job-anchor" />
        <p v-if="startError" class="t-alert" data-tone="fault" role="alert" data-testid="imagery-start-error">
          {{ startError }}
        </p>
        <div
          v-if="status.job.state === 'running'"
          class="progress"
          role="status"
          aria-live="polite"
          data-testid="imagery-progress"
        >
          <label for="imagery-progress-bar">
            Downloading: {{ status.job.blocks_done }} of {{ status.job.blocks_total }} blocks.
            Each block takes 10 to 40 seconds from the USGS server.
          </label>
          <progress
            id="imagery-progress-bar"
            :max="Math.max(1, status.job.blocks_total)"
            :value="status.job.blocks_done"
          />
        </div>
        <p
          v-else-if="status.job.state === 'failed'"
          class="t-alert"
          data-tone="fault"
          role="alert"
          data-testid="imagery-failed"
        >
          <span class="t-alert__lead">The last download did not finish.</span>
          {{ status.job.error }} Blocks already fetched are kept; downloading the same area again continues
          from there.
        </p>
        <p v-else-if="status.job.state === 'done'" class="t-text" role="status" data-testid="imagery-done">
          Download finished. Zoom in on the map to see the sharp picture.
        </p>

        <div class="actions">
          <button
            type="button"
            class="t-btn"
            :disabled="busy || !boundaryBox"
            :aria-describedby="boundaryBox ? undefined : 'imagery-no-boundary'"
            data-testid="imagery-download-boundary"
            @click="start(boundaryBox)"
          >
            Download around the boundary
          </button>
          <span v-if="!boundaryBox" id="imagery-no-boundary" class="t-muted t-small">
            No boundary is saved yet. Use a place below.
          </span>
        </div>

        <form class="place" novalidate @submit.prevent="startPlace">
          <fieldset :disabled="busy">
            <legend>Download around a place</legend>
            <div class="place-grid">
              <label for="imagery-lat">Latitude
                <input
                  id="imagery-lat"
                  v-model.trim="lat"
                  class="form-control"
                  inputmode="decimal"
                  autocomplete="off"
                  :aria-invalid="!!placeError"
                  aria-describedby="imagery-place-hint"
                >
              </label>
              <label for="imagery-lon">Longitude
                <input
                  id="imagery-lon"
                  v-model.trim="lon"
                  class="form-control"
                  inputmode="decimal"
                  autocomplete="off"
                  :aria-invalid="!!placeError"
                  aria-describedby="imagery-place-hint"
                >
              </label>
              <label for="imagery-size">Area
                <select id="imagery-size" v-model.number="halfSide" class="form-control">
                  <option :value="100">200 m square</option>
                  <option :value="250">500 m square</option>
                  <option :value="500">1 km square</option>
                </select>
              </label>
            </div>
            <p id="imagery-place-hint" class="t-muted t-small">
              Decimal degrees, for example 38.8895 and -77.0353. Right-click a spot in any online map to copy them.
            </p>
            <p v-if="placeError" class="field-error" role="alert" data-testid="imagery-place-error">{{ placeError }}</p>
            <button type="submit" class="t-btn" data-testid="imagery-download-place">Download this area</button>
          </fieldset>
        </form>

        <p class="t-muted t-small t-text">
          The picture is a planning aid and can be a metre or more off. The boundary of record is the one
          recorded from the mower's RTK position.
        </p>
      </template>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { bboxAround, bboxOfPoints, useLocalImagery, type Bbox } from '@/composables/useLocalImagery'

const props = defineProps<{
  /** The saved boundary's corners; empty when none is saved. */
  boundary: Array<{ latitude: number; longitude: number }>
}>()

const { status, error, refresh, download, stopPolling } = useLocalImagery()

const jobRef = ref<HTMLElement | null>(null)
const startError = ref<string | null>(null)
const placeError = ref<string | null>(null)
const starting = ref(false)
const lat = ref('')
const lon = ref('')
const halfSide = ref(250)

const busy = computed(() => starting.value || status.value?.job.state === 'running')
// 40 m beyond the boundary, so the headland and what lies just outside are in the picture.
const boundaryBox = computed<Bbox | null>(() =>
  props.boundary.length >= 3 ? bboxOfPoints(props.boundary, 40) : null
)

const heldText = computed(() => {
  const s = status.value
  if (!s || !s.regions.length) return 'No sharp imagery yet'
  const mb = (s.cache_bytes / 1_048_576).toFixed(1)
  const areas = s.regions.length === 1 ? '1 area' : `${s.regions.length} areas`
  return `${areas}, ${mb} MB`
})

// Offer the boundary's middle as the place, once, when there is one.
watch(
  boundaryBox,
  (box) => {
    if (!box || lat.value || lon.value) return
    lat.value = ((box[1] + box[3]) / 2).toFixed(6)
    lon.value = ((box[0] + box[2]) / 2).toFixed(6)
  },
  { immediate: true }
)

async function start(box: Bbox | null) {
  if (!box || busy.value) return
  starting.value = true
  startError.value = await download(box)
  starting.value = false
  await nextTick()
  jobRef.value?.scrollIntoView?.({ block: 'center' })
}

async function startPlace() {
  const la = Number(lat.value)
  const lo = Number(lon.value)
  if (lat.value === '' || lon.value === '' || !Number.isFinite(la) || !Number.isFinite(lo)) {
    placeError.value = 'Enter both the latitude and the longitude as numbers.'
    return
  }
  if (la < -85 || la > 85 || lo < -180 || lo > 180) {
    placeError.value = 'Latitude must be between -85 and 85, longitude between -180 and 180.'
    return
  }
  placeError.value = null
  await start(bboxAround(la, lo, halfSide.value))
}

onMounted(() => void refresh())
onBeforeUnmount(stopPolling)
</script>

<style scoped>
.imagery {
  margin-bottom: var(--space-md);
}
.actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-sm) var(--space-md);
  margin: var(--space-md) 0;
}
.progress {
  display: grid;
  gap: var(--space-xs);
  margin: var(--space-md) 0;
}
progress {
  width: 100%;
  height: 12px;
  accent-color: var(--signal-cyan);
}
.place fieldset {
  min-width: 0;
  margin: 0 0 var(--space-md);
  padding: var(--space-md);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
}
.place legend {
  padding: 0 var(--space-sm);
  font-weight: 700;
}
.place-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 160px), 1fr));
  gap: var(--space-md);
}
.place-grid label {
  display: grid;
  gap: var(--space-xs);
  font-size: var(--text-label);
}
.place-grid .form-control {
  min-height: var(--touch-min);
  width: 100%;
  font-size: 1rem;
}
.field-error {
  margin: 0 0 var(--space-sm);
  color: var(--status-fault-text);
}
.t-alert .t-btn {
  margin-left: var(--space-sm);
}
</style>
