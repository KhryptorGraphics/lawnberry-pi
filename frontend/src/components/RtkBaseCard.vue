<template>
  <div class="card" :class="{ 'card--stale': isStale || !!error }" data-testid="rtk-base-card">
    <div class="card-title">Own base station</div>

    <div
      v-if="error"
      class="alert alert--fault"
      role="alert"
      data-testid="rtk-base-error"
    >
      <strong>{{ error }}</strong>
      <span v-if="lastOkAt"> What is shown below was last read {{ ageText }} ago.</span>
      <span v-else> Nothing is shown as fine while it cannot be read.</span>
      <button
        class="btn"
        type="button"
        data-testid="rtk-base-retry"
        @click="load"
      >
        Retry
      </button>
    </div>
    <p
      v-else-if="lastOkAt === null"
      class="note"
      role="status"
      data-testid="rtk-base-loading"
    >
      Reading the base station…
    </p>
    <p
      v-else-if="isStale"
      class="alert alert--warn"
      role="status"
      data-testid="rtk-base-stale"
    >
      No update for {{ ageText }}. What is shown below was true then.
    </p>

    <template v-if="report">
      <p v-if="!report.configured" class="note" data-testid="rtk-base-unconfigured">
        No own base is configured, so the rover takes its corrections from the NTRIP caster. Set
        <code>RTK_BASE_ADDR</code> in the backend's environment to watch the project's own base here.
      </p>
      <template v-else>
        <div class="kv"><span>Address</span><code data-testid="rtk-base-address">{{ addressText }}</code></div>
        <div class="kv">
          <span>Stream</span>
          <strong :class="report.reachable ? 'ok' : 'warn'" data-testid="rtk-base-stream">{{ report.reachable ? 'answers' : 'NOT answering' }}</strong>
        </div>
        <div class="kv"><span>Newest frame</span><span data-testid="rtk-base-age">{{ frameAgeText }}</span></div>

        <p v-if="!report.reachable" class="note" data-testid="rtk-base-silent">
          No RTCM3 frame with a valid checksum arrived within about 2 s: the base is off, has not
          started streaming, or cannot be reached from the mower.
        </p>
        <template v-else>
          <div class="kv"><span>Messages</span><code data-testid="rtk-base-messages">{{ messageText }}</code></div>
          <div class="kv"><span>Observations</span><code data-testid="rtk-base-systems">{{ systemsText }}</code></div>
          <p v-if="!hasPosition" class="note note--warn" data-testid="rtk-base-no-position">
            No station position message (1005 or 1006) in the stream: a rover cannot place the base.
          </p>
          <p v-if="systems.length === 0" class="note note--warn" data-testid="rtk-base-no-observations">
            No MSM4, MSM5 or MSM7 observation message in the stream. The rover's receiver accepts
            nothing else, so it cannot get an RTK fix from this stream.
          </p>
          <p class="note note--muted" data-testid="rtk-base-caution">
            A valid frame shows that the stream is alive. It does not show that any observation
            message holds a satellite: the base's own panel lists the satellites per constellation.
          </p>
        </template>
      </template>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import type { RtkBaseStatus } from '@/types/rtk'

const props = withDefaults(defineProps<{ autoRefresh?: boolean; refreshKey?: number }>(), {
  autoRefresh: true,
  refreshKey: 0,
})

const api = useApiService()
const report = ref<RtkBaseStatus | null>(null)
const error = ref<string | null>(null)
const lastOkAt = ref<number | null>(null)
const now = ref(Date.now())

// The route probes the base over TCP and caches its answer for 5 s, so asking more often than
// that only repeats the cached answer.
const POLL_MS = 5000
const STALE_AFTER_MS = 3 * POLL_MS
const isStale = computed(() => lastOkAt.value !== null && now.value - lastOkAt.value > STALE_AFTER_MS)
const ageText = computed(() => (lastOkAt.value === null ? 'never' : formatAge(now.value - lastOkAt.value)))

// RTCM 3 MSM message numbers: a constellation's base number plus the MSM level 1..7.
const MSM_BASES: Array<[number, string]> = [
  [1070, 'GPS'], [1080, 'GLONASS'], [1090, 'Galileo'], [1100, 'SBAS'],
  [1110, 'QZSS'], [1120, 'BeiDou'], [1130, 'NavIC'],
]
// The rover's receiver (LC29H-DA) accepts MSM4, MSM5 and MSM7 (docs/rtk-base-station-lc29h-bs.md).
const USABLE_MSM_LEVELS = [4, 5, 7]

function isBaseReport(value: unknown): value is RtkBaseStatus {
  const v = value as Partial<RtkBaseStatus> | null
  return !!v && typeof v === 'object' && typeof v.configured === 'boolean' && Array.isArray(v.message_types)
}

let inflight = false
async function load() {
  if (inflight) return
  inflight = true
  try {
    const resp = await api.get<RtkBaseStatus>('/api/v2/rtk/base')
    const data: unknown = resp?.data
    if (!isBaseReport(data)) {
      error.value = 'The mower answered, but not with a base station report.'
      return
    }
    report.value = data
    lastOkAt.value = Date.now()
    now.value = lastOkAt.value
    error.value = null
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the base station')
  } finally {
    inflight = false
  }
}

const types = computed(() => (report.value?.message_types ?? []).filter(Number.isInteger))
const hasPosition = computed(() => types.value.includes(1005) || types.value.includes(1006))
const systems = computed(() => {
  const found: string[] = []
  for (const type of types.value) {
    const base = MSM_BASES.find(([start]) => type > start && type <= start + 7)
    if (!base) continue
    const level = type - base[0]
    if (USABLE_MSM_LEVELS.includes(level)) found.push(`${base[1]} MSM${level}`)
  }
  return found
})
const addressText = computed(() => {
  const r = report.value
  if (!r || !r.address) return 'not reported'
  return r.port == null ? r.address : `${r.address}:${r.port}`
})
const frameAgeText = computed(() => {
  const age = report.value?.rtcm_age_s
  return age == null || !Number.isFinite(age) ? 'no frame' : `${age.toFixed(1)} s`
})
const messageText = computed(() => (types.value.length ? types.value.join(', ') : 'none decoded'))
const systemsText = computed(() => (systems.value.length ? systems.value.join(', ') : 'none'))

let poll: ReturnType<typeof setInterval> | null = null
let clock: ReturnType<typeof setInterval> | null = null
onMounted(() => {
  void load()
  poll = setInterval(() => { if (props.autoRefresh) void load() }, POLL_MS)
  clock = setInterval(() => { now.value = Date.now() }, 1000)
})
onUnmounted(() => {
  if (poll) clearInterval(poll)
  if (clock) clearInterval(clock)
})
watch(() => props.refreshKey, () => { void load() })
</script>

<style scoped>
.card { border: 1px solid var(--primary-light); border-radius: 6px; padding: .75rem 1rem; background: rgba(0,0,0,0.25); }
.card--stale { border-style: dashed; opacity: .75; }
.card-title { color: var(--text-muted); font-weight: 600; margin-bottom: .5rem; text-transform: uppercase; letter-spacing: .5px; }
.kv { display: flex; align-items: center; justify-content: space-between; padding: .25rem 0; gap: 1rem; }
.kv code { color: var(--accent-cyan); min-width: 0; overflow-wrap: anywhere; text-align: right; }
.ok { color: var(--accent-green); }
.warn { color: var(--warning); }
.note { margin: .5rem 0 0; color: var(--text); overflow-wrap: anywhere; }
.note--warn { color: var(--warning); }
.note--muted { color: var(--text-muted); font-size: .9em; }
.alert { margin: 0 0 .5rem; padding: .75rem 1rem; border: 1px solid var(--border-strong); border-radius: 6px; color: var(--text); overflow-wrap: anywhere; }
.alert--fault { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.12); }
.alert--warn { border-color: var(--warning); background: rgb(var(--amber-rgb) / 0.12); }
.btn { background: var(--accent-green); color: var(--text-on-accent); border: none; padding: .5rem .9rem; cursor: pointer; border-radius: 4px; margin-left: .75rem; min-height: var(--touch-min); }
.btn:hover { filter: brightness(1.1); }
</style>
