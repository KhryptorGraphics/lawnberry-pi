<template>
  <div class="retro-card events-card">
    <div class="card-header">
      <h3>◢ SYSTEM LOG ◣</h3>
      <div class="log-indicator" />
    </div>
    <div class="card-content">
      <div class="events-terminal">
        <div
          v-for="event in recentEvents"
          :key="event.id"
          class="log-entry"
          :class="event.level"
        >
          <span class="log-time">[{{ formatTime(event.timestamp) }}]</span>
          <span class="log-level">{{ event.level.toUpperCase() }}:</span>
          <span class="log-message">{{ event.message }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
interface DashboardEvent {
  id: number
  timestamp: Date
  message: string
  level: 'info' | 'success' | 'warning' | 'error'
}

defineProps<{
  recentEvents: DashboardEvent[]
  formatTime: (timestamp: Date) => string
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

/* Event-card-specific rules (moved verbatim from DashboardView.vue). */
.events-terminal {
  background: var(--surface-0);
  border: 2px solid var(--signal-cyan);
  padding: 1rem;
  max-height: 300px;
  overflow-y: auto;
  font-family: var(--font-mono);
}

.log-entry {
  display: flex;
  margin-bottom: 0.5rem;
  font-size: 0.9rem;
  line-height: 1.4;
}

.log-time {
  color: var(--text-muted);
  margin-right: 1rem;
  min-width: 80px;
}

.log-level {
  margin-right: 1rem;
  min-width: 60px;
  font-weight: 700;
}

.log-entry.info .log-level {
  color: var(--signal-cyan);
}

.log-entry.success .log-level {
  color: var(--status-ok);
}

.log-entry.warning .log-level {
  color: var(--status-warn);
}

.log-entry.error .log-level {
  color: var(--status-fault);
  animation: errorBlink 2s ease-in-out infinite;
}

@keyframes errorBlink {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.6; }
}

.log-message {
  flex: 1;
  color: var(--signal-cyan);
}
</style>
