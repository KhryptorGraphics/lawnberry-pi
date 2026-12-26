<template>
  <section class="t-panel thor" aria-labelledby="thor-title" data-testid="thor-card">
    <header class="t-panel__head">
      <h3 id="thor-title" class="t-panel__title">{{ gpuName }} link</h3>
      <StatusBadge
        :tone="badge.tone"
        :text="badge.text"
        :stale="!!linkError && !!link"
        :prefix="`${gpuName} link`"
        data-testid="thor-badge"
      />
    </header>
    <div class="t-panel__body">
      <p class="t-muted t-small t-text">
        The {{ gpuName }} plans; the Pi decides. Every leg of a {{ gpuName }} plan still passes the saved map,
        the fix gate and the obstacle guard.
      </p>

      <div
        v-if="linkError"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="thor-link-error"
      >
        <p class="t-alert__lead">{{ linkError }}</p>
        <p v-if="link" class="t-text">What is shown is the last reading, {{ linkAgeText }} old.</p>
        <button
          type="button"
          class="t-btn"
          data-testid="thor-retry"
          @click="refresh"
        >
          Retry
        </button>
      </div>
      <div v-else-if="!link" class="t-skeleton" role="status">
        <span class="visually-hidden">Reading the {{ gpuName }} link…</span>
      </div>

      <template v-if="link">
        <NotAvailable
          v-if="link.enabled === null"
          kind="not-configured"
          :what="`${gpuName} link`"
          :reason="link.error"
          action="Fix config/thor_link.yaml or config/thor_link.local.yaml (their keys are checked strictly), then restart the backend."
          compact
          data-testid="thor-config-error"
        />
        <NotAvailable
          v-else-if="!link.enabled"
          kind="not-configured"
          :what="`${gpuName} link`"
          reason="Off: config/thor_link.yaml sets enabled: false and config/thor_link.local.yaml does not turn it on, so the mower is on local control only."
          :action="`docs/tractor-platform.md, on enabling the link, lists what the Pi and the ${gpuName} need first.`"
          compact
          data-testid="thor-off"
        />
        <NotAvailable
          v-else-if="!link.running"
          kind="not-available"
          :what="`${gpuName} link`"
          :reason="link.error ?? 'Enabled, but not running; the backend log says why.'"
          compact
          data-testid="thor-not-running"
        />

        <dl class="t-kv" data-testid="thor-facts">
          <template v-if="link.running">
            <dt>Downlink</dt>
            <dd data-testid="thor-fresh">{{ link.fresh ? 'Fresh' : 'Not fresh: nothing accepted inside the timeout' }}</dd>
            <dt>Plan</dt>
            <dd data-testid="thor-plan-age">{{ planText }}</dd>
            <dt>Safe hold</dt>
            <dd data-testid="thor-hold">{{ holdText }}</dd>
            <template v-if="link.follower">
              <dt>Follower</dt>
              <dd data-testid="thor-follower">{{ followerText }}</dd>
            </template>
          </template>
          <template v-if="link.geofence">
            <dt>Geofence</dt>
            <dd data-testid="thor-geofence">
              <StatusBadge :tone="fenceBadge.tone" :text="fenceBadge.text" prefix="Geofence" />
              {{ fenceText }}
            </dd>
          </template>
          <template v-if="link.detections">
            <dt>Detections up</dt>
            <dd data-testid="thor-detections">{{ uplinkDetectionsText }}</dd>
          </template>
        </dl>
      </template>

      <section class="t-sub" aria-labelledby="thor-uploads-title" data-testid="thor-uploads">
        <h4 id="thor-uploads-title" class="t-sub__title">Training uploads</h4>
        <p
          v-if="uploadsError"
          class="t-alert"
          data-tone="fault"
          role="alert"
          data-testid="thor-uploads-error"
        >
          {{ uploadsError }}
        </p>
        <p v-else-if="!uploads" class="t-muted t-text" role="status">Reading the upload queue…</p>
        <template v-else>
          <p v-if="!uploads.enabled" class="t-text" data-testid="thor-uploads-off">
            Off: recorded sessions stay on the Pi until <code>THOR_UPLOAD_ENABLED=1</code> is set.
          </p>
          <dl v-else class="t-kv">
            <dt>Uploader</dt>
            <dd data-testid="thor-uploader">{{ uploads.running ? 'Running' : 'Enabled, not started' }}</dd>
            <dt>Server</dt>
            <dd class="mono" data-testid="thor-server">{{ uploads.server ?? 'not reported' }}</dd>
            <dt>Queue</dt>
            <dd data-testid="thor-queue">{{ queueText }}</dd>
            <template v-if="newest">
              <dt>Newest</dt>
              <dd data-testid="thor-newest">{{ newestText }}</dd>
            </template>
          </dl>
        </template>
      </section>
    </div>
  </section>
</template>

<script setup lang="ts">
// Ground truth: backend/src/api/routers/thor.py (GET /api/v2/thor/link, /api/v2/thor/uploads),
// services/thor_link_wiring.py (ThorLinkRuntime.status, compare_fence_with_saved_map) and
// services/thor_link_service.py (HoldReason). Read only: nothing here changes the link.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import { DEFAULT_GPU_HOST_NAME, gpuHostName } from '@/utils/gpuHost'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import NotAvailable from '@/components/ui/NotAvailable.vue'
import type { Tone } from '@/utils/controllerView'

export interface ThorLink {
  running: boolean
  /** null: config/thor_link.yaml could not be read (``error`` says why). */
  enabled: boolean | null
  error: string | null
  fresh?: boolean
  plan_age_s?: number | null
  geofence?: { equal: boolean | null; reason: string | null }
  detections?: { reason?: string | null; [k: string]: unknown }
  safe_hold?: boolean
  hold_reason?: string | null
  hold_fault?: boolean
  hold_error?: string | null
  follower?: { state: string; reason: string | null; [k: string]: unknown }
}
export interface ThorUploadTask {
  task_id: string
  session_id: string
  status: string
  progress_percent: number
  last_error: string
  created_at: string
}
export interface ThorUploads {
  enabled: boolean
  running: boolean
  server: string | null
  tasks: ThorUploadTask[]
}

const LINK_URL = '/api/v2/thor/link'
const UPLOADS_URL = '/api/v2/thor/uploads'
const POLL_MS = 3000

const api = useApiService()
const gpuName = ref(DEFAULT_GPU_HOST_NAME)
// services/thor_link_service.py HoldReason, in words; an unknown one is spelled out, never raw.
const holdWords = computed<Record<string, string>>(() => ({
  no_link: `nothing accepted from the ${gpuName.value} since the start`,
  link_timeout: 'no downlink inside the timeout',
  plan_stale: 'the plan is older than its limit',
  paused: `the ${gpuName.value} asked for a pause`,
  neutral_unconfirmed: 'the plan is usable, but neutral is not confirmed',
}))
const link = ref<ThorLink | null>(null)
const linkError = ref<string | null>(null)
const linkAt = ref<number | null>(null)
const uploads = ref<ThorUploads | null>(null)
const uploadsError = ref<string | null>(null)
const nowMs = ref(Date.now())

function isLink(body: unknown): body is ThorLink {
  const b = body as ThorLink
  return !!b && typeof b === 'object' && typeof b.running === 'boolean' && 'enabled' in b
}
function isUploads(body: unknown): body is ThorUploads {
  const b = body as ThorUploads
  return !!b && typeof b === 'object' && typeof b.enabled === 'boolean' && Array.isArray(b.tasks)
}

async function loadLink() {
  try {
    const body = (await api.get(LINK_URL)).data
    if (!isLink(body)) {
      linkError.value = `The mower answered, but not with a ${gpuName.value} link status.`
      return
    }
    gpuName.value = gpuHostName(body, gpuName.value)
    link.value = body
    linkAt.value = Date.now()
    linkError.value = null
  } catch (e) {
    linkError.value = failureMessage(e, `Could not read the ${gpuName.value} link`)
  }
}
async function loadUploads() {
  try {
    const body = (await api.get(UPLOADS_URL)).data
    if (!isUploads(body)) {
      uploadsError.value = 'The mower answered, but not with an upload queue.'
      return
    }
    gpuName.value = gpuHostName(body, gpuName.value)
    uploads.value = body
    uploadsError.value = null
  } catch (e) {
    uploadsError.value = failureMessage(e, 'Could not read the upload queue')
  }
}
async function refresh() {
  nowMs.value = Date.now()
  await Promise.all([loadLink(), loadUploads()])
}

const linkAgeText = computed(() => (linkAt.value === null ? 'never read' : formatAge(nowMs.value - linkAt.value)))

const badge = computed<{ tone: Tone; text: string }>(() => {
  const l = link.value
  if (!l) return { tone: 'unknown', text: linkError.value ? 'Unavailable' : 'Reading' }
  if (l.enabled === null) return { tone: 'fault', text: 'Config error' }
  if (!l.enabled) return { tone: 'unknown', text: 'Off' }
  if (!l.running) return { tone: 'fault', text: 'Not running' }
  if (l.safe_hold) return { tone: 'warn', text: 'Safe hold' }
  return l.fresh ? { tone: 'ok', text: 'Fresh' } : { tone: 'warn', text: 'Not fresh' }
})

const planText = computed(() => {
  const age = link.value?.plan_age_s
  return typeof age === 'number' ? `${age.toFixed(1)} s old` : 'No plan'
})
const holdText = computed(() => {
  const l = link.value
  if (!l?.safe_hold) return 'No'
  const reason = l.hold_reason
  const why = reason ? holdWords.value[reason] ?? reason.replace(/_/g, ' ') : 'reason not reported'
  const fault = l.hold_fault ? ` Neutral not confirmed${l.hold_error ? `: ${l.hold_error}` : ''}.` : ''
  return `Holding: ${why}.${fault}`
})
const followerText = computed(() => {
  const f = link.value?.follower
  if (!f) return ''
  return f.reason ? `${f.state.replace(/_/g, ' ')}: ${f.reason}` : f.state.replace(/_/g, ' ')
})
const fenceBadge = computed<{ tone: Tone; text: string }>(() => {
  const equal = link.value?.geofence?.equal
  if (equal === true) return { tone: 'ok', text: 'Same' }
  if (equal === false) return { tone: 'fault', text: 'Differs' }
  return { tone: 'unknown', text: 'Not compared' }
})
const fenceText = computed(() => {
  const g = link.value?.geofence
  if (!g) return ''
  if (g.equal === true) return 'The link accepts plans inside the saved boundary and exclusion zones.'
  return g.reason ?? 'No reason reported.'
})
const uplinkDetectionsText = computed(() => {
  const reason = link.value?.detections?.reason
  return reason ? `Not sent: ${reason}` : 'Sent with each uplink'
})

const queueText = computed(() => {
  const tasks = uploads.value?.tasks ?? []
  if (!tasks.length) return 'Empty: no recorded session is waiting'
  const counts = new Map<string, number>()
  for (const t of tasks) counts.set(t.status, (counts.get(t.status) ?? 0) + 1)
  return [...counts].map(([status, n]) => `${n} ${status}`).join(', ')
})
const newest = computed(() => uploads.value?.tasks[0] ?? null)
const newestText = computed(() => {
  const t = newest.value
  if (!t) return ''
  const pct = `${Math.round(t.progress_percent)} %`
  return `${t.session_id || t.task_id}: ${t.status}, ${pct}${t.last_error ? `. ${t.last_error}` : ''}`
})

let timer: ReturnType<typeof setInterval> | null = null
onMounted(async () => {
  await refresh()
  timer = setInterval(refresh, POLL_MS)
})
onUnmounted(() => {
  if (timer) clearInterval(timer)
})
</script>

<style scoped>
.thor .mono {
  font-family: var(--font-mono);
}
.thor code {
  font-family: var(--font-mono);
  color: var(--signal-cyan);
}
</style>
