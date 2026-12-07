<template>
  <section class="t-panel imu-source" aria-labelledby="imu-source-title" data-testid="imu-source">
    <header class="t-panel__head">
      <h2 id="imu-source-title" class="t-panel__title">IMU source</h2>
      <StatusBadge
        :tone="badge.tone"
        :text="badge.text"
        :stale="!!error && !!status"
        prefix="IMU"
        data-testid="imu-source-badge"
      />
    </header>
    <div class="t-panel__body">
      <div
        v-if="error"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="imu-source-error"
      >
        <p class="t-alert__lead">{{ error }}</p>
        <p v-if="status" class="t-text">What is shown is the last reading, {{ readAgeText }} old.</p>
        <button
          type="button"
          class="t-btn"
          data-testid="imu-source-retry"
          @click="load"
        >
          Retry
        </button>
      </div>
      <div v-else-if="!status" class="t-skeleton" role="status">
        <span class="visually-hidden">Reading the IMU source…</span>
      </div>

      <dl v-if="status" class="t-kv" data-testid="imu-source-facts">
        <dt>Where it is read</dt>
        <dd data-testid="imu-where">{{ where }}</dd>
        <template v-if="showAge">
          <dt>{{ status.stream ? 'Last frame' : 'Last sample' }}</dt>
          <dd data-testid="imu-age">{{ ageText }}</dd>
        </template>
        <template v-if="status.stream">
          <dt>Stream</dt>
          <dd data-testid="imu-stream">{{ streamText }}</dd>
        </template>
        <template v-if="status.source === 'unavailable'">
          <dt>Why no reading</dt>
          <dd data-testid="imu-detail">{{ status.detail || 'The backend gave no reason.' }}</dd>
        </template>
      </dl>
    </div>
  </section>
</template>

<script setup lang="ts">
// Ground truth: backend/src/api/routers/sensors.py (GET /api/v2/sensors/imu/status, IMUSummary) and
// drivers/sensors/bno085_driver.py (status(): source real / simulated / unavailable, the age of the
// last accepted sample, and for the Alta's stream (transport remote-udp) the sender's counters).
// An older backend answers none of source, detail or stream, and a last_read_age_s of 0.0 that is
// not an age; this card then says "Not reported" and shows no age.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import type { Tone } from '@/utils/controllerView'

export interface ImuStream {
  accepted: number
  rejected: number
  peer: string | null
  [k: string]: unknown
}
export interface ImuStatus {
  initialized: boolean | null
  running: boolean | null
  last_read_age_s: number | null
  last_reading: Record<string, unknown> | null
  /** Absent on a backend older than the honest status. */
  source?: string | null
  detail?: string | null
  stream?: ImuStream | null
}

const URL = '/api/v2/sensors/imu/status'
const POLL_MS = 3000

const api = useApiService()
const status = ref<ImuStatus | null>(null)
const error = ref<string | null>(null)
const readAt = ref<number | null>(null)
const nowMs = ref(Date.now())

function isStatus(body: unknown): body is ImuStatus {
  return !!body && typeof body === 'object' && !Array.isArray(body) && 'last_read_age_s' in body
}

async function load() {
  nowMs.value = Date.now()
  try {
    const body = (await api.get(URL)).data
    if (!isStatus(body)) {
      error.value = 'The mower answered, but not with an IMU status.'
      return
    }
    status.value = body
    readAt.value = Date.now()
    error.value = null
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the IMU status')
  }
}

const readAgeText = computed(() => (readAt.value === null ? 'never read' : formatAge(nowMs.value - readAt.value)))

const badge = computed<{ tone: Tone; text: string }>(() => {
  const s = status.value
  if (!s) return { tone: 'unknown', text: error.value ? 'Unavailable' : 'Reading' }
  if (s.source === 'real') return { tone: 'ok', text: 'Real' }
  if (s.source === 'simulated') return { tone: 'sim', text: 'Simulated' }
  if (s.source === 'unavailable') return { tone: 'fault', text: 'No reading' }
  return { tone: 'unknown', text: 'Not reported' }
})

// Only what the answer proves: a stream block means the Alta's Sense HAT; a fresh real sample with
// no stream block is read here; an unavailable IMU without one is not known to be either.
const where = computed(() => {
  const s = status.value
  if (!s) return ''
  if (s.stream) return 'Sense HAT on the Alta, over Ethernet'
  if (s.source === 'simulated') return 'Simulated: no sensor is being read'
  if (s.source === 'real') return 'Read on this computer, not streamed from the Alta'
  if (s.source === 'unavailable') return 'Not known: nothing is reading it'
  return 'This backend does not report where the IMU is read'
})

// The age is the driver's own (since the last accepted sample or frame). It is not an age for a
// simulated sensor (always 0.0) or an older backend (a constant 0.0), so neither shows one.
const showAge = computed(() => status.value?.source === 'real' || status.value?.source === 'unavailable')
const ageText = computed(() => {
  const age = status.value?.last_read_age_s
  if (typeof age !== 'number') return 'None yet'
  return age < 1 ? `${Math.round(age * 1000)} ms old` : `${formatAge(age * 1000)} old`
})
const streamText = computed(() => {
  const st = status.value?.stream
  if (!st) return ''
  const from = st.peer ? `from ${st.peer}: ` : ''
  return `${from}${st.accepted} frames accepted, ${st.rejected} rejected`
})

let timer: ReturnType<typeof setInterval> | null = null
onMounted(async () => {
  await load()
  timer = setInterval(load, POLL_MS)
})
onUnmounted(() => {
  if (timer) clearInterval(timer)
})
</script>
