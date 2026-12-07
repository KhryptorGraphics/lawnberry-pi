<template>
  <section class="card stereo" aria-labelledby="stereo-title" data-testid="stereo-card">
    <div class="card-header head">
      <h3 id="stereo-title">Stereo camera</h3>
      <span class="badge" :class="badge.cls" data-testid="stereo-badge">{{ badge.text }}</span>
    </div>
    <div class="card-body">
      <p class="which" data-testid="stereo-which">
        USB stereo camera, two eyes: the camera the Hailo detector reads (its left eye). The Pi
        Camera v2 feed is the one the Alta NPU detector reads.
      </p>

      <fieldset class="eyes">
        <legend class="sr-only">Eye shown</legend>
        <label v-for="option in VIEWS" :key="option.value" class="eye">
          <input
            v-model="feed.view.value"
            type="radio"
            name="stereo-eye"
            :value="option.value"
            :data-testid="`stereo-eye-${option.value}`"
          >
          <span>{{ option.label }}</span>
        </label>
      </fieldset>

      <div
        class="viewport"
        :class="{ 'viewport--empty': !pictureShown }"
        :style="pictureShown ? { aspectRatio } : undefined"
        data-testid="stereo-viewport"
        :data-phase="feed.phase.value"
      >
        <img
          v-if="feed.streamUrl.value"
          ref="image"
          :src="feed.streamUrl.value"
          :alt="imageAlt"
          class="frame"
          :hidden="!pictureShown"
          data-testid="stereo-image"
          @load="feed.handleStreamLoad"
          @error="feed.handleStreamError"
        >
        <div v-if="overlay" class="overlay" data-testid="stereo-overlay">
          <p class="overlay-title" role="status">{{ overlay.title }}</p>
          <p v-if="overlay.detail" class="overlay-detail" data-testid="stereo-overlay-detail">
            {{ overlay.detail }}
          </p>
          <button
            v-if="overlay.retry"
            type="button"
            class="btn btn-sm btn-secondary"
            data-testid="stereo-retry"
            @click="retry"
          >
            Check again
          </button>
        </div>
        <p v-if="feed.phase.value === 'dark'" class="chip" data-testid="stereo-dark">
          Dark scene: the frame is nearly black. The camera is delivering; this is the room, not a
          fault.
        </p>
      </div>

      <dl class="facts" data-testid="stereo-facts">
        <div class="fact">
          <dt>State</dt>
          <dd data-testid="stereo-state">{{ stateLine }}</dd>
        </div>
        <div class="fact">
          <dt>Frame age</dt>
          <dd data-testid="stereo-age">{{ ageText }}</dd>
        </div>
        <div class="fact">
          <dt>Resolution</dt>
          <dd data-testid="stereo-resolution">{{ resolutionText }}</dd>
        </div>
        <div class="fact">
          <dt>Brightness (0-255)</dt>
          <dd data-testid="stereo-brightness">{{ brightnessText }}</dd>
        </div>
      </dl>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { STEREO_STALE_S, useStereoFeed, type StereoView } from '@/composables/useStereoFeed'

const VIEWS: Array<{ value: StereoView; label: string }> = [
  { value: 'left', label: 'Left' },
  { value: 'right', label: 'Right' },
  { value: 'both', label: 'Both' },
]

const image = ref<HTMLImageElement | null>(null)
const feed = useStereoFeed({ image })

onMounted(() => feed.start())
onBeforeUnmount(() => feed.stop())

const seconds = (value: number | null) => (value === null ? null : `${value.toFixed(2)} s`)
const luma = (value: number | null) => (value === null ? null : value.toFixed(1))

const imageAlt = computed(
  () =>
    ({
      left: 'Live stereo camera, left eye',
      right: 'Live stereo camera, right eye',
      both: 'Live stereo camera, left eye beside right eye',
    })[feed.view.value]
)

// A stream the backend refused has no picture to show: the explanation takes its place, in flow,
// so it is never clipped to the picture's shape.
const pictureShown = computed(
  () => feed.streamUrl.value !== null && feed.streamState.value !== 'error'
)

// The picture's shape before it has loaded, so the card does not jump: one eye is 4:3, both
// eyes (each at half size, side by side) are 8:3.
const aspectRatio = computed(() => {
  const eye = feed.status.eyeWidth ?? 1280
  const height = feed.status.height ?? 960
  return feed.view.value === 'both' ? `${eye} / ${height / 2}` : `${eye} / ${height}`
})

const badge = computed(() => {
  switch (feed.phase.value) {
    case 'live':
      return { text: 'LIVE', cls: 'badge-on' }
    case 'dark':
      return { text: 'DARK', cls: 'badge-warn' }
    case 'connecting':
      return { text: 'CONNECTING', cls: 'badge-off' }
    case 'stale':
    case 'stream-error':
      return { text: 'NO FRAMES', cls: 'badge-warn' }
    case 'failed':
      return { text: 'FAILED', cls: 'badge-fault' }
    case 'disabled':
    case 'unavailable':
      return { text: 'OFF', cls: 'badge-off' }
    default:
      return { text: feed.statusPending.value ? 'READING' : 'NO STATUS', cls: 'badge-off' }
  }
})

const staleDetail = computed(() => {
  const age = feed.status.lastFrameAgeS
  if (age === null) return 'The camera is open but has not delivered a frame yet.'
  return `The newest frame is ${age.toFixed(1)} s old; frames older than ${STEREO_STALE_S} s are not shown.`
})

interface Overlay {
  title: string
  detail: string | null
  retry: boolean
}

const overlay = computed<Overlay | null>(() => {
  if (feed.statusPending.value) {
    return { title: 'Reading the camera status…', detail: null, retry: false }
  }
  switch (feed.phase.value) {
    case 'unreachable':
      return {
        title: 'Camera status unavailable',
        detail: feed.status.error ?? 'The camera status could not be read.',
        retry: true,
      }
    case 'unavailable':
      return {
        title: 'Camera service not running',
        detail: feed.status.error ?? 'The camera service cannot be reached.',
        retry: true,
      }
    case 'failed':
      return {
        title: 'Camera not delivering',
        detail: feed.status.error ?? 'The camera service reports a failure without a reason.',
        retry: true,
      }
    case 'disabled':
      return {
        title: 'Stereo camera disabled',
        detail: feed.status.error ?? 'The stereo camera is not enabled in config/hardware.yaml.',
        retry: false,
      }
    case 'stale':
      return { title: 'No fresh frame', detail: staleDetail.value, retry: true }
    case 'connecting':
      return { title: 'Connecting to the stream…', detail: null, retry: false }
    case 'stream-error':
      return {
        title: 'Stream refused',
        detail: 'The backend did not start the stream; trying again.',
        retry: true,
      }
    default:
      return null
  }
})

const stateLine = computed(() => {
  if (feed.statusPending.value) return 'Reading…'
  const status = feed.status
  switch (status.state) {
    case 'active':
      return feed.delivering.value ? 'Active' : 'Active, but no fresh frame'
    case 'failed':
      return `Failed${status.error ? `: ${status.error}` : ''}`
    case 'disabled':
    case 'unconfigured':
      return `Disabled${status.error ? `: ${status.error}` : ''}`
    case 'unavailable':
      return 'Camera service not running'
    default:
      return 'Unknown'
  }
})

const ageText = computed(() => seconds(feed.status.lastFrameAgeS) ?? '—')

const resolutionText = computed(() => {
  const { width, height, eyeWidth } = feed.status
  if (width === null || height === null) return '—'
  return eyeWidth === null
    ? `${width}×${height}`
    : `${width}×${height} (${eyeWidth}×${height} per eye)`
})

const brightnessText = computed(() => {
  if (feed.streamState.value !== 'live') return 'not measured (no picture)'
  const { left, right } = feed.brightness
  const parts = [
    left === null ? null : `left ${luma(left)}`,
    right === null ? null : `right ${luma(right)}`,
  ].filter((part): part is string => part !== null)
  return parts.length ? parts.join(' · ') : 'measuring…'
})

async function retry() {
  await feed.refreshStatus()
  if (feed.delivering.value) feed.reconnect()
}
</script>

<style scoped>
/* Card shell: duplicated from CameraFeedCard.vue (scoped CSS stamps the parent scope id on a
   child's root element only). */
.card {
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-lg);
  margin-bottom: 0;
  min-width: 0;
}
.card-header {
  background: var(--surface-2);
  padding: var(--space-md) var(--space-lg);
  border-bottom: 1px solid var(--border-strong);
  border-radius: var(--radius-lg) var(--radius-lg) 0 0;
}
.card-body {
  padding: var(--space-md) var(--space-lg) var(--space-lg);
}
@media (max-width: 480px) {
  .card-header {
    padding: var(--space-md);
  }
  .card-body {
    padding: var(--space-md);
  }
}
.head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-sm);
  flex-wrap: wrap;
}
.head h3 {
  margin: 0;
  font-size: var(--text-heading);
  color: var(--accent-green);
}

.which {
  margin: 0 0 var(--space-md);
  max-width: 62ch;
  color: var(--text-muted);
  font-size: var(--text-label);
}

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

/* Left / Right / Both: native radios, so arrow keys and a screen reader work as they should. */
.eyes {
  display: inline-flex;
  margin: 0 0 var(--space-md);
  padding: 0;
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  overflow: hidden;
  max-width: 100%;
}
.eye {
  position: relative;
  display: flex;
  min-width: 4.5rem;
}
.eye + .eye {
  border-left: 1px solid var(--border-strong);
}
.eye input {
  position: absolute;
  inset: 0;
  margin: 0;
  opacity: 0;
  cursor: pointer;
}
.eye span {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: var(--touch-min);
  padding: 0 var(--space-md);
  color: var(--text);
  background: var(--surface-2);
  font-weight: 600;
}
.eye input:checked + span {
  background: var(--accent-green);
  color: var(--text-on-accent);
}
.eye input:focus-visible + span {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: calc(-1 * var(--focus-ring-width));
}
.eye input:not(:checked):hover + span {
  background: var(--border-strong);
}

.viewport {
  position: relative;
  width: 100%;
  background: var(--surface-0);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  overflow: hidden;
}
.viewport--empty {
  display: flex;
  min-height: 11rem;
}
.viewport--empty .overlay {
  position: static;
  flex: 1;
  background: none;
}
.frame[hidden] {
  display: none;
}
.frame {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.overlay {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: var(--space-sm);
  padding: var(--space-md);
  text-align: center;
  background: color-mix(in srgb, var(--surface-0) 86%, transparent);
  color: var(--text);
  overflow: auto;
}
.overlay-title {
  margin: 0;
  font-weight: 700;
  font-size: var(--text-body);
}
.overlay-detail {
  margin: 0;
  max-width: 52ch;
  color: var(--text-muted);
  font-size: var(--text-label);
  overflow-wrap: anywhere;
}
.chip {
  position: absolute;
  left: var(--space-sm);
  right: var(--space-sm);
  bottom: var(--space-sm);
  margin: 0;
  padding: var(--space-xs) var(--space-sm);
  border: 1px dashed var(--warning);
  border-radius: var(--radius-sm);
  background: color-mix(in srgb, var(--surface-0) 82%, transparent);
  color: var(--text);
  font-size: var(--text-small);
}

.facts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(11rem, 1fr));
  gap: var(--space-sm) var(--space-md);
  margin: var(--space-md) 0 0;
}
.fact {
  min-width: 0;
}
.fact dt {
  color: var(--text-muted);
  font-size: var(--text-small);
}
.fact dd {
  margin: 0;
  font-weight: 600;
  overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
}

.badge {
  padding: 0.25rem 0.6rem;
  border-radius: var(--radius-sm);
  font-size: 0.75rem;
  font-weight: 700;
  white-space: nowrap;
}
.badge-on {
  background: rgb(var(--mint-rgb) / 0.2);
  color: var(--accent-green);
  border: 1px solid var(--accent-green);
}
.badge-off {
  background: var(--surface-2);
  color: var(--text-muted);
  border: 1px solid var(--border-strong);
}
.badge-warn {
  background: rgb(var(--amber-rgb) / 0.2);
  color: var(--warning);
  border: 1px dashed var(--warning);
}
.badge-fault {
  background: rgb(var(--danger-rgb) / 0.2);
  color: var(--status-fault-text);
  border: 1px solid var(--danger);
}

.btn {
  padding: 0.5rem 1rem;
  min-height: var(--touch-min);
  border: none;
  border-radius: var(--radius-sm);
  font-weight: 600;
  cursor: pointer;
}
.btn-secondary {
  background: var(--border-strong);
  color: var(--text);
}
.btn:focus-visible {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: var(--focus-ring-offset);
}
</style>
