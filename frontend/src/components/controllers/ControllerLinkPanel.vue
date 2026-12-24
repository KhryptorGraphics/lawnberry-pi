<template>
  <PanelCard
    title="Controller link"
    title-id="link-title"
    :tone="panelTone"
  >
    <template #badge>
      <StatusBadge
        :tone="summary.tone"
        :text="summary.text"
        prefix="Controller link"
        :stale="summary.stale"
      />
    </template>

    <!-- Rule 5 of the contract: a latch outlives the peer's return. Both facts, together. -->
    <p
      v-if="latched && status.peer.status === 'ok'"
      class="t-alert"
      data-tone="warn"
      data-testid="latched-peer-back"
    >
      <span class="t-alert__lead">The peer is back and the fault is still latched.</span>
      That is by design: a latch clears only on a deliberate re-arm, not when the peer returns.
    </p>

    <section class="t-sub" aria-labelledby="heartbeat-title">
      <h3 id="heartbeat-title" class="t-sub__title">Heartbeat</h3>
      <dl class="t-kv">
        <dt>Peer</dt>
        <dd data-testid="peer-status">
          <StatusBadge :tone="peer.tone" :text="peer.text" prefix="Peer" />
          <span v-if="status.peer.detail" class="t-muted detail"> {{ status.peer.detail }}</span>
        </dd>

        <dt>Last heard</dt>
        <dd data-testid="last-heard">
          <strong>{{ reportedAgeText(status.peer.last_seen_age_ms) }}</strong>
          <span v-if="status.peer.last_seen_age_ms !== null" class="t-muted"> before the report</span>
          <span class="t-muted"> (report received {{ receivedAgo }} ago)</span>
          <div
            v-if="status.peer.last_seen_age_ms !== null"
            class="gauge"
            role="meter"
            aria-label="Heartbeat age against the late and lost thresholds"
            :aria-valuemin="0"
            :aria-valuemax="gaugeMax"
            :aria-valuenow="Math.min(status.peer.last_seen_age_ms, gaugeMax)"
            :aria-valuetext="`${status.peer.last_seen_age_ms} ms, peer ${peer.text}`"
          >
            <div class="gauge__fill" :data-tone="peer.tone" :style="{ width: gaugeFill }" />
            <span class="gauge__tick" :style="{ left: lateAt }" />
            <span class="gauge__tick" :style="{ left: lostAt }" />
          </div>
        </dd>

        <dt>Thresholds</dt>
        <dd data-testid="thresholds">
          sent every {{ status.heartbeat.period_ms }} ms, late at {{ status.heartbeat.late_after_ms }} ms,
          lost at {{ status.heartbeat.lost_after_ms }} ms
        </dd>

        <dt>Heartbeat</dt>
        <dd>
          <StatusBadge :tone="hb.tone" :text="hb.text" prefix="Heartbeat" />
          <span class="t-muted detail"> {{ status.heartbeat.detail }}</span>
          <NotAvailable
            v-if="status.heartbeat.designed_transport === false"
            compact
            kind="not-available"
            what="Bench test, not the mower's link"
            :reason="`The heartbeat runs over ${status.heartbeat.transport ?? 'a transport'} (WiFi), which is not a designed controller link.`"
            action="Set the transport to halow or ethernet in config/controllers.yaml before relying on this link."
            data-testid="heartbeat-bench"
          />
        </dd>

        <dt>Counts</dt>
        <dd>
          sent {{ status.heartbeat.sent }}, received {{ status.peer.received }}, rejected
          {{ status.peer.rejected }}
        </dd>

        <dt>Peer hears this one</dt>
        <dd>{{ hearsUs }}</dd>
      </dl>
      <p
        v-if="status.heartbeat.error"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="heartbeat-error"
      >
        <span class="t-alert__lead">Heartbeat transport error.</span> {{ status.heartbeat.error }}
      </p>
    </section>

    <section class="t-sub" aria-labelledby="failover-title">
      <h3 id="failover-title" class="t-sub__title">Failover state ({{ acts ? 'stops the mower' : 'stops nothing now' }})</h3>
      <ol class="steps" aria-label="Failover states">
        <li
          v-for="step in STEPS"
          :key="step.id"
          :aria-current="status.failover.state === step.id ? 'step' : undefined"
          :class="{ 'steps__now': status.failover.state === step.id }"
          :data-tone="status.failover.state === step.id ? failover.tone : undefined"
        >
          {{ step.label }}
          <span v-if="status.failover.state === step.id" class="steps__tag">now</span>
          <span v-else-if="step.note" class="steps__note">{{ step.note }}</span>
        </li>
      </ol>
      <dl class="t-kv">
        <dt>State</dt>
        <dd data-testid="failover-state">
          <StatusBadge :tone="failover.tone" :text="failover.text" prefix="Failover state" />
        </dd>
        <dt>In plain words</dt>
        <dd>{{ failoverWords(status.failover.state) }}</dd>
        <dt>Backend says</dt>
        <dd>{{ status.failover.detail }}</dd>
        <template v-if="status.failover.since">
          <dt>Since</dt>
          <dd>
            {{ sinceText }}
            <span v-if="status.failover.since_age_s !== null" class="t-muted">
              ({{ status.failover.since_age_s.toFixed(1) }} s in this state when reported)
            </span>
          </dd>
        </template>
        <template v-if="status.failover.reason">
          <dt>Why</dt>
          <dd data-testid="latch-reason">{{ latchReasonWords(status.failover.reason) }}</dd>
        </template>
      </dl>

      <div v-if="latched" class="rearm">
        <button
          type="button"
          class="t-btn"
          data-tone="warn"
          data-testid="rearm-button"
          aria-describedby="rearm-note"
          :disabled="rearming"
          @click="emit('rearm')"
        >
          {{ rearming ? 'Clearing…' : 'Re-arm: clear fault…' }}
        </button>
        <p id="rearm-note" class="t-muted t-small t-text">
          <template v-if="acts">
            Re-arm lets the mower be authorised again. It moves nothing by itself: authorise on the Manual Control
            page afterwards.
          </template>
          <template v-else>
            Re-arm clears the fault shown here. Nothing on the mower changes. {{ whyNot }}
          </template>
          Each controller holds its own latch; this clears the one on this backend,
          so clear the other one on its own. The backend refuses while the peer is lost or cannot hear this
          controller<template v-if="status.peer.status !== 'ok'"> (the peer is {{ peer.text.toLowerCase() }} now)</template>.
        </p>
        <p
          v-if="rearmMessage"
          class="t-alert"
          :data-tone="rearmMessage.ok ? 'ok' : 'fault'"
          :role="rearmMessage.ok ? 'status' : 'alert'"
          data-testid="rearm-message"
        >
          {{ rearmMessage.text }}
        </p>
      </div>
      <p
        v-else-if="rearmMessage?.ok"
        class="t-alert"
        data-tone="ok"
        role="status"
        data-testid="rearm-message"
      >
        {{ rearmMessage.text }}
      </p>
    </section>

    <section class="t-sub" aria-labelledby="authority-title">
      <h3 id="authority-title" class="t-sub__title">What this page does and does not do</h3>
      <div class="t-alert" data-tone="signal" data-testid="authority-note">
        <template v-if="acts">
          <p class="t-alert__lead">A lost peer stops the mower.</p>
          <p class="t-text">
            Authority is "{{ status.authority }}": on peer loss this controller revokes the authorisation, switches
            the blade off, brings the levers to neutral and the throttle to idle, and refuses to authorise until the
            peer is back and somebody re-arms. It cannot reach the other controller's outputs. Action taken now:
            {{ actionWords }}.
          </p>
        </template>
        <template v-else>
          <p class="t-alert__lead">A lost peer stops nothing right now.</p>
          <p class="t-text">
            {{ whyNot }} Authority is "{{ status.authority }}", action taken "{{ status.failover.action_taken }}".
          </p>
        </template>
      </div>
      <p class="t-text">
        <strong>The whole design, not all of it wired:</strong> when one controller is lost, the survivor revokes run, start, blade
        and movement permission and requests blade off and engine off on its own outputs. The backup never
        takes over driving.
      </p>
      <details class="t-details">
        <summary>The design's own wording ({{ status.failover.documented_response.length }} points)</summary>
        <ul class="t-list">
          <li v-for="line in status.failover.documented_response" :key="line">{{ line }}</li>
        </ul>
      </details>
      <details class="t-details">
        <summary>What is needed before all of it works ({{ status.failover.needed_to_act.length }} items)</summary>
        <ul class="t-list">
          <li v-for="line in status.failover.needed_to_act" :key="line">{{ line }}</li>
        </ul>
      </details>
      <p class="t-muted t-small t-text" data-testid="not-detected">
        Nothing here detects: both controllers failing, a shared power loss, a stuck relay, a jammed linkage, or
        a controller that hangs while it still sends heartbeats.
      </p>
    </section>
  </PanelCard>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { ControllersStatus } from '@/types/controllers'
import {
  failoverBadge,
  failoverWords,
  heartbeatBadge,
  latchReasonWords,
  peerBadge,
  reportedAgeText,
  type LinkSummary,
} from '@/utils/controllerView'
import { formatAge } from '@/utils/freshness'
import PanelCard from './PanelCard.vue'
import NotAvailable from '@/components/ui/NotAvailable.vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{
  status: ControllersStatus
  summary: LinkSummary
  /** ms since this page last received a valid status */
  receivedAgeMs: number | null
  rearming: boolean
  rearmMessage: { ok: boolean; text: string } | null
}>()

const emit = defineEmits<{ rearm: [] }>()

const STEPS = [
  { id: 'boot_disarmed', label: 'Boot disarmed', note: '' },
  { id: 'peer_validated', label: 'Peer validated', note: '' },
  { id: 'run_authorized', label: 'Run authorised', note: 'not produced yet' },
  { id: 'fault_latched', label: 'Fault latched', note: '' },
] as const

const peer = computed(() => peerBadge(props.status.peer.status))
const hb = computed(() => heartbeatBadge(props.status.heartbeat.state))
const failover = computed(() => failoverBadge(props.status.failover.state))
const latched = computed(() => props.status.failover.state === 'fault_latched')
const acts = computed(() => props.status.authority === 'stop')
// While it does not act, the backend names the reason first.
const whyNot = computed(() => props.status.failover.needed_to_act[0] ?? '')
const actionWords = computed(
  () =>
    ({
      none: 'none',
      stopped: 'the mower was stopped, every output confirmed',
      stop_not_confirmed: 'stop commanded, NOT confirmed on every output',
    })[props.status.failover.action_taken] ?? props.status.failover.action_taken
)
const panelTone = computed(() =>
  props.summary.tone === 'fault' ? 'fault' : props.summary.tone === 'warn' ? 'warn' : null
)

const receivedAgo = computed(() => (props.receivedAgeMs === null ? 'never' : formatAge(props.receivedAgeMs)))
const hearsUs = computed(() => {
  const v = props.status.peer.hears_us
  return v === null ? 'not known yet' : v ? 'yes' : 'no'
})

// The gauge shows the age AS REPORTED against the thresholds the backend reports.
const gaugeMax = computed(() => Math.max(1, Math.round(props.status.heartbeat.lost_after_ms * 1.5)))
const pct = (ms: number) => `${Math.min(100, (ms / gaugeMax.value) * 100).toFixed(1)}%`
const gaugeFill = computed(() => pct(props.status.peer.last_seen_age_ms ?? 0))
const lateAt = computed(() => pct(props.status.heartbeat.late_after_ms))
const lostAt = computed(() => pct(props.status.heartbeat.lost_after_ms))

const sinceText = computed(() => {
  const since = props.status.failover.since
  if (!since) return ''
  const d = new Date(since)
  return Number.isNaN(d.getTime()) ? since : d.toLocaleTimeString([], { hour12: false })
})

</script>

<style scoped>
.detail {
  overflow-wrap: anywhere;
}

.gauge {
  position: relative;
  height: 10px;
  margin-top: var(--space-sm);
  background: rgb(var(--cyan-rgb) / 0.08);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  overflow: hidden;
}
.gauge__fill {
  height: 100%;
  background: var(--tone);
}
.gauge__tick {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 2px;
  background: var(--text);
}

.steps {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-xs) var(--space-sm);
  margin: 0;
  padding: 0;
  list-style: none;
}
.steps li {
  display: inline-flex;
  align-items: center;
  gap: var(--space-xs);
  min-height: 28px;
  padding: 2px var(--space-sm);
  color: var(--text-muted);
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  font-size: var(--text-small);
  text-transform: uppercase;
  letter-spacing: var(--tracking-label);
}
.steps li.steps__now {
  color: var(--text);
  font-weight: 700;
  border: 2px solid var(--tone);
  background: color-mix(in srgb, var(--tone) 14%, var(--surface-0));
}
.steps__tag {
  color: var(--tone);
}
.steps li[data-tone='fault'] .steps__tag {
  color: var(--status-fault-text);
}
.steps__note {
  text-transform: none;
  letter-spacing: 0;
}

.rearm {
  display: grid;
  gap: var(--space-sm);
  justify-items: start;
}

.t-details summary {
  display: flex;
  align-items: center;
  min-height: var(--touch-min);
  cursor: pointer;
  color: var(--signal-cyan);
}
</style>
