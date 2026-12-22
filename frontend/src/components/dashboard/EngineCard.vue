<template>
  <div class="retro-card engine-card">
    <div class="card-header">
      <h4>ENGINE</h4>
      <span class="badge" :class="badgeClass">{{ badgeLabel }}</span>
    </div>
    <div class="card-content engine-content">
      <div class="metric-line">
        <span class="metric-label">Moving</span>
        <span class="metric-value">{{ moving ? 'YES' : 'NO' }}</span>
      </div>
      <NotAvailable
        v-if="engine === 'running'"
        compact
        kind="not-fitted"
        what="Engine-run sensor"
        reason="No engine-run switch: the mark is inferred from the INA3221 charging voltage."
        action="Look at the mower: the engine may have stalled."
        data-testid="engine-card-note"
      />
      <NotAvailable
        v-if="engineKillOutput === false"
        compact
        kind="not-wired"
        what="Engine-kill output"
        reason="Nothing can stop the engine from software."
        action="Stop the engine at the mower."
        data-testid="engine-card-kill"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import NotAvailable from '@/components/ui/NotAvailable.vue'

// Presentational only — engine/moving is the confirmed minimal telemetry
// scope for the tractor platform (no fuel/RPM/battery fields; twin-lever
// hydrostatic drive has no gear selector to show). Badge classes match
// TractorControlView.vue's existing .badge-on/.badge-off/.badge-estop.
const props = defineProps<{
  engine: 'off' | 'starting' | 'running'
  emergencyStopActive: boolean
  moving: boolean
  /** The backend's honesty flag: false while nothing can stop the engine from software. */
  engineKillOutput?: boolean
}>()

const badgeClass = computed(() =>
  props.emergencyStopActive ? 'badge-estop' : props.engine === 'running' ? 'badge-on' : 'badge-off'
)
// There is no engine-run switch: "running" is a mark inferred from the charging voltage, so the
// card says assumed, never RUNNING (06-backend-state-additions.md: engine_state).
const badgeLabel = computed(() => {
  if (props.emergencyStopActive) return 'E-STOP'
  if (props.engine === 'running') return 'ASSUMED RUNNING'
  if (props.engine === 'starting') return 'CRANKING'
  return 'OFF'
})
</script>

<style scoped>
/*
 * Shared card-shell primitives (.card-header, .card-content, .metric-*)
 * duplicated here from PowerCard.vue/DashboardView.vue — Vue's scoped CSS
 * only stamps the parent's scope-id onto a child component's ROOT element,
 * not nested elements inside this template, so each card keeps its own copy.
 * .retro-card itself is styled once in DashboardView.vue and applies here
 * because this component's root element also carries that parent scope-id.
 */
.card-header {
  background: rgb(var(--cyan-rgb) / 0.1);
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--signal-cyan);
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.card-header h4 {
  margin: 0;
  font-size: 1.1rem;
  font-weight: 700;
  letter-spacing: 2px;
  color: var(--signal-cyan);
  text-shadow: 0 0 10px rgb(var(--cyan-rgb) / calc(0.7 * var(--glow-alpha)));
}

.card-content {
  padding: 1.5rem;
}

.engine-content {
  display: grid;
  gap: 0.6rem;
}

.metric-line {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.9rem;
  letter-spacing: 1px;
}

.metric-label {
  color: rgb(var(--cyan-rgb) / 0.7);
  text-transform: uppercase;
}

.metric-value {
  color: var(--status-warn);
  font-weight: 600;
  font-size: 1.25rem;
  text-transform: capitalize;
}

.badge {
  padding: 0.25rem 0.6rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  text-transform: uppercase;
}

.badge-on {
  background: rgb(var(--green-rgb) / 0.15);
  color: var(--status-ok);
}

.badge-off {
  background: rgb(var(--ink-rgb) / 0.15);
  color: var(--text-muted);
}

.badge-estop {
  background: rgb(var(--red-rgb) / 0.15);
  color: var(--status-fault-text);
}

.engine-content :deep(.na) {
  margin-top: 0.8rem;
}
</style>
