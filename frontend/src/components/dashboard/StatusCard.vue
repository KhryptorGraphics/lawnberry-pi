<template>
  <div class="retro-card status-card">
    <div class="card-header">
      <h3>◢ SYSTEM STATUS ◣</h3>
      <div class="status-indicator" :class="systemStatusClass" />
    </div>
    <div class="card-content">
      <div class="status-row">
        <span class="status-label">UPTIME:</span>
        <span class="status-value uptime">{{ uptime }}</span>
      </div>
      <div class="status-row">
        <span class="status-label">CONNECTION:</span>
        <span class="status-value" :class="connectionStatusClass">{{ connectionStatus }}</span>
      </div>
      <div class="status-row">
        <span class="status-label">STATUS:</span>
        <span class="status-value" :class="systemStatusClass">{{ systemStatus }}</span>
      </div>
      <div class="status-row">
        <span class="status-label">MODE:</span>
        <span class="status-value" data-testid="dashboard-mode">{{ currentMode }}</span>
      </div>
      <p
        v-if="hold"
        class="status-hold"
        :class="{ 'status-hold--fault': hold.cause === 'sensor' }"
        :role="hold.cause === 'sensor' ? 'alert' : 'status'"
        data-testid="dashboard-hold"
      >
        <strong>{{ HOLD_TITLE }}</strong> {{ HOLD_RUN_WORDS[hold.run] }}: {{ holdText(hold) }}
      </p>
      <div class="status-row">
        <span class="status-label">PROGRESS:</span>
        <span class="status-value">{{ progress.toFixed(0) }}%</span>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import type { ObstacleHold } from '@/types/control'
import { HOLD_RUN_WORDS, HOLD_TITLE, holdText } from '@/utils/missionText'

defineProps<{
  systemStatusClass: string
  uptime: string
  connectionStatusClass: string
  connectionStatus: string
  systemStatus: string
  currentMode: string
  progress: number
  /** The run that stands because of the obstacle stop; null when none does. */
  hold: ObstacleHold | null
}>()
</script>

<style scoped>
/*
 * Shared card-shell primitives duplicated from DashboardView.vue — see
 * PowerCard.vue for why (Vue scoped CSS only stamps the parent scope-id
 * onto a child's ROOT element, not nested elements). Keep in sync.
 */
.card-header {
  background: rgb(var(--cyan-rgb) / 0.1);
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--signal-cyan);
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.card-header h3, .card-header h4 {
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

.status-indicator, .power-indicator, .activity-pulse, .log-indicator {
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--status-unknown);
  box-shadow: 0 0 15px currentColor;
  animation: pulse 2s ease-in-out infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes pulse {
  0%, 100% { transform: scale(1); opacity: 0.8; }
  50% { transform: scale(1.3); opacity: 1; }
}

.status-indicator.active, .power-indicator.active {
  background: var(--status-ok);
  color: var(--status-ok);
}

.status-indicator.warning {
  background: var(--status-warn);
  color: var(--status-warn);
}

.status-indicator.error {
  background: var(--status-fault);
  color: var(--status-fault);
}

/* Status-card-specific rules (moved verbatim from DashboardView.vue). */
.status-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 1rem;
  padding: 0.5rem 0;
  border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.2);
}

.status-row:last-child {
  border-bottom: none;
}

.status-label {
  font-weight: 700;
  letter-spacing: 1px;
  color: var(--status-warn);
  text-shadow: 0 0 5px rgb(var(--yellow-rgb) / calc(0.5 * var(--glow-alpha)));
}

.status-value {
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 1px;
}

.status-value.status-active, .status-value.uptime {
  color: var(--status-ok);
  text-shadow: 0 0 10px rgb(var(--green-rgb) / calc(0.7 * var(--glow-alpha)));
}

.status-value.status-warning {
  color: var(--status-warn);
  text-shadow: 0 0 10px rgb(var(--yellow-rgb) / calc(0.7 * var(--glow-alpha)));
}

.status-value.status-error {
  color: var(--status-fault);
  text-shadow: 0 0 10px rgb(var(--red-rgb) / calc(0.7 * var(--glow-alpha)));
}

.status-value.status-unknown {
  color: var(--text-muted);
}

.status-hold {
  margin: 0 0 1rem;
  padding: 0.5rem 0.75rem;
  border: 1px solid var(--status-warn);
  border-radius: 4px;
  overflow-wrap: anywhere;
}

.status-hold--fault {
  border-color: var(--status-fault);
}
</style>
