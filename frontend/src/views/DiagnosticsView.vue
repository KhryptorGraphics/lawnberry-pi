<template>
  <div class="diagnostics-view" data-testid="diagnostics-view">
    <header class="page-head">
      <div class="page-head__text">
        <h1>Diagnostics</h1>
        <p class="t-muted t-text">
          What the backend holds about itself, its services and the safety chain, and its log. Read only.
          <span data-testid="diag-read-age">{{ readLine }}</span>
        </p>
      </div>
      <button
        type="button"
        class="t-btn"
        data-testid="diag-refresh"
        :disabled="loading"
        @click="load"
      >
        {{ loading ? 'Reading…' : 'Refresh' }}
      </button>
    </header>

    <div
      v-if="error"
      class="t-alert"
      data-tone="fault"
      role="alert"
      data-testid="diag-error"
    >
      <p class="t-alert__lead">{{ error }}</p>
      <p class="t-text">
        {{ summary ? `What is shown below was read ${ageText} ago and may not be current.` : 'Nothing is shown as fine while the backend cannot be read.' }}
      </p>
      <button
        type="button"
        class="t-btn"
        data-testid="diag-retry"
        :disabled="loading"
        @click="load"
      >
        Retry
      </button>
    </div>

    <div
      v-if="!summary && !error"
      class="t-skeleton"
      role="status"
      data-testid="diag-loading"
    >
      <span class="visually-hidden">Reading the diagnostics…</span>
    </div>

    <template v-if="summary">
      <div
        v-if="summary.backend.sim_mode"
        class="t-alert"
        data-tone="sim"
        data-testid="diag-sim"
      >
        <p class="t-alert__lead">Simulated.</p>
        <p class="t-text">
          SIM_MODE is on: the backend runs simulated drivers, so the service states below are not the mower's
          hardware.
        </p>
      </div>

      <div class="grid">
        <PanelCard title="Backend" title-id="diag-backend-title" data-testid="diag-backend">
          <dl class="t-kv">
            <dt>Version</dt>
            <dd data-testid="diag-version">{{ summary.backend.version }}</dd>
            <dt>Commit</dt>
            <dd data-testid="diag-commit">
              <code v-if="summary.backend.commit">{{ summary.backend.commit.slice(0, 12) }}</code>
              <template v-else>
                <StatusBadge tone="unknown" text="Not available" prefix="Commit" />
                {{ summary.backend.commit_note ?? 'The backend did not say why.' }}
              </template>
            </dd>
            <dt>Uptime</dt>
            <dd data-testid="diag-uptime">
              <template v-if="uptimeS !== null">{{ formatUptime(uptimeS) }}</template>
              <template v-else>
                <StatusBadge tone="unknown" text="Not available" prefix="Uptime" />
                {{ summary.backend.uptime_source ?? 'The backend did not say why.' }}
              </template>
            </dd>
            <dt>Data</dt>
            <dd data-testid="diag-mode">
              <StatusBadge
                :tone="summary.backend.sim_mode ? 'sim' : 'ok'"
                :text="summary.backend.sim_mode ? 'Simulated' : 'Real hardware'"
                prefix="Data"
              />
            </dd>
            <dt>Process</dt>
            <dd>PID {{ summary.backend.pid }}, Python {{ summary.backend.python }}</dd>
          </dl>
        </PanelCard>

        <PanelCard
          title="E-stop"
          title-id="diag-estop-title"
          :tone="summary.estop.latched ? 'fault' : null"
          data-testid="diag-estop"
        >
          <template #badge>
            <StatusBadge
              :tone="summary.estop.latched ? 'fault' : 'ok'"
              :text="summary.estop.latched ? 'Latched' : 'Not latched'"
              prefix="E-stop"
              data-testid="diag-estop-state"
            />
          </template>
          <p v-if="summary.estop.latched" class="t-text" data-testid="diag-estop-reason">
            {{ summary.estop.reason ? `Reason: ${summary.estop.reason}` : 'The backend holds no reason for this latch.' }}
          </p>
          <p v-else class="t-text">The backend's E-stop latch is clear.</p>
          <p class="t-muted t-small t-text">
            Clearing the latch is done from the E-stop control at the bottom of every page, not here.
          </p>
        </PanelCard>
      </div>

      <PanelCard title="Services" title-id="diag-services-title" data-testid="diag-services">
        <template v-if="summary.backend.sim_mode" #badge>
          <StatusBadge tone="sim" text="Simulated hardware" />
        </template>
        <p v-if="!summary.services.length" class="t-text">The backend listed no services.</p>
        <ul v-else class="services">
          <li
            v-for="svc in summary.services"
            :key="svc.id"
            class="service"
            :data-testid="`diag-service-${svc.id}`"
          >
            <div class="service__head">
              <span class="service__name">{{ svc.name }}</span>
              <StatusBadge
                :tone="serviceTone(svc)"
                :text="serviceText(svc)"
                :prefix="svc.name"
                data-testid="diag-service-state"
              />
            </div>
            <p v-if="serviceUnavailable(svc)" class="t-text" data-testid="diag-service-reason">
              {{ svc.detail || 'The backend holds no state for it and did not say why.' }}
            </p>
            <p v-else-if="svc.detail" class="t-text t-small">{{ svc.detail }}</p>
            <p class="t-muted t-small t-text">From {{ svc.source }}</p>
          </li>
        </ul>
      </PanelCard>

      <PanelCard title="Recent safety events" title-id="diag-events-title" data-testid="diag-events">
        <p v-if="!summary.safety_events.length" class="t-text" data-testid="diag-events-empty">
          No safety event is recorded.
        </p>
        <ol v-else class="events">
          <li
            v-for="(evt, i) in summary.safety_events"
            :key="`${evt.at}-${i}`"
            class="event"
            data-testid="diag-event"
          >
            <div class="service__head">
              <StatusBadge :tone="eventTone(evt.kind)" :text="eventText(evt.kind)" />
              <time v-if="evt.at" :datetime="evt.at" class="t-small">{{ formatTime(evt.at) }}</time>
              <span v-else class="t-small t-muted">time not recorded</span>
            </div>
            <p v-if="evt.reason" class="t-text">{{ evt.reason }}</p>
            <p v-if="evt.detail" class="t-text t-small">{{ evt.detail }}</p>
            <p class="t-muted t-small t-text">From {{ evt.source }}</p>
          </li>
        </ol>
        <!-- Open when the list is empty: an E-stop from the dock is not recorded, so empty is normal. -->
        <details class="note" :open="!summary.safety_events.length">
          <summary>What is and is not recorded</summary>
          <p class="t-text t-small" data-testid="diag-events-note">{{ summary.safety_events_note }}</p>
        </details>
      </PanelCard>
    </template>

    <LogViewer />
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import type { Tone } from '@/utils/controllerView'
import PanelCard from '@/components/controllers/PanelCard.vue'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import LogViewer from '@/components/diagnostics/LogViewer.vue'
import {
  SAFETY_KIND_TEXT,
  formatUptime,
  serviceText,
  serviceTone,
  serviceUnavailable,
  type DiagnosticsSummary,
  type SafetyKind,
} from '@/components/diagnostics/types'

const api = useApiService()
const REFRESH_MS = 10_000

const summary = ref<DiagnosticsSummary | null>(null)
const error = ref<string | null>(null)
const loading = ref(false)
const readAt = ref<number | null>(null)
const now = ref(Date.now())

function isSummary(b: unknown): b is DiagnosticsSummary {
  const s = b as DiagnosticsSummary
  return !!s && !!s.backend && Array.isArray(s.services) && !!s.estop && Array.isArray(s.safety_events)
}

async function load() {
  if (loading.value) return
  loading.value = true
  try {
    const body = (await api.get('/api/v2/diagnostics/summary')).data
    if (!isSummary(body)) {
      error.value = 'The mower answered, but not with a diagnostics summary.'
      return
    }
    summary.value = body
    readAt.value = Date.now()
    now.value = readAt.value
    error.value = null
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the diagnostics')
  } finally {
    loading.value = false
  }
}

// Uptime counts on from the backend's figure on a client clock: no request per second.
const uptimeS = computed(() => {
  const up = summary.value?.backend.uptime_s
  if (typeof up !== 'number' || readAt.value === null) return null
  return up + (now.value - readAt.value) / 1000
})
const ageText = computed(() => (readAt.value === null ? 'never' : formatAge(now.value - readAt.value)))
const readLine = computed(() => (readAt.value === null ? '' : `Read ${ageText.value} ago.`))

function eventText(kind: string) {
  return SAFETY_KIND_TEXT[kind as SafetyKind] ?? kind.replace(/_/g, ' ')
}
function eventTone(kind: string): Tone {
  if (kind === 'estop_trigger') return 'fault'
  if (kind === 'interlock_activate') return 'warn'
  if (kind === 'estop_clear' || kind === 'interlock_clear') return 'ok'
  return 'unknown'
}
function formatTime(iso: string) {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString()
}

let clock: ReturnType<typeof setInterval> | null = null
let refresh: ReturnType<typeof setInterval> | null = null
onMounted(() => {
  void load()
  clock = setInterval(() => (now.value = Date.now()), 1000)
  refresh = setInterval(() => {
    if (!document.hidden) void load()
  }, REFRESH_MS)
})
onBeforeUnmount(() => {
  if (clock) clearInterval(clock)
  if (refresh) clearInterval(refresh)
})

defineExpose({ load, uptimeS })
</script>

<style scoped>
.diagnostics-view {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
  color: var(--text);
}
.page-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: var(--space-sm) var(--space-md);
}
.page-head__text {
  min-width: 0;
}
.page-head h1 {
  margin: 0 0 var(--space-xs);
  overflow-wrap: anywhere;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 22rem), 1fr));
  gap: var(--space-md);
  align-items: start;
}
.services,
.events {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: var(--space-sm);
}
.service,
.event {
  display: grid;
  gap: var(--space-xs);
  padding-bottom: var(--space-sm);
  border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.2);
  min-width: 0;
}
.service:last-child,
.event:last-child {
  border-bottom: none;
  padding-bottom: 0;
}
.service__head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-xs) var(--space-sm);
  min-width: 0;
}
.service__name {
  font-weight: 700;
  overflow-wrap: anywhere;
}
.note summary {
  cursor: pointer;
  min-height: var(--touch-min);
  display: flex;
  align-items: center;
  text-decoration: underline;
  text-underline-offset: 3px;
}
code {
  font-family: var(--font-mono);
  overflow-wrap: anywhere;
}
</style>
