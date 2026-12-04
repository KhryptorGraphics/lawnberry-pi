<template>
  <div class="retro-card telemetry-card">
    <div class="card-header">
      <h4>VELOCITY</h4>
      <div class="speed-icon">🚀</div>
    </div>
    <div class="card-content">
      <div class="metric-value" data-testid="speed-value">{{ speedDisplay }} <span class="unit">{{ speedUnit }}</span></div>
      <div class="speed-trend" :class="speedTrendClass">
        {{ speedTrend > 0 ? '▲' : speedTrend < 0 ? '▼' : '▬' }} {{ Math.abs(speedTrend) }}%
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
defineProps<{
  speedDisplay: string
  speedUnit: string
  speedTrendClass: string
  speedTrend: number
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
  text-align: center;
}

.speed-icon {
  font-size: 1.5rem;
  filter: drop-shadow(0 0 10px currentColor);
}

.metric-value {
  font-size: 2rem;
  font-weight: 900;
  color: var(--signal-cyan);
  font-family: var(--font-display);
  text-shadow:
    0 0 20px rgb(var(--cyan-rgb) / calc(0.8 * var(--glow-alpha))),
    0 0 40px rgb(var(--cyan-rgb) / calc(0.4 * var(--glow-alpha))),
    0 2px 4px rgba(0, 0, 0, 0.8);
  margin-bottom: 0.8rem;
  letter-spacing: 3px;
  position: relative;
  text-transform: uppercase;
}

.metric-value::after {
  content: '';
  position: absolute;
  bottom: -4px;
  left: 0;
  right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--signal-cyan), transparent);
  opacity: 0.6;
  animation: metricUnderline 2s ease-in-out infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes metricUnderline {
  0%, 100% { opacity: 0.4; transform: scaleX(0.8); }
  50% { opacity: 0.8; transform: scaleX(1.2); }
}

.metric-value .unit {
  font-size: 1.5rem;
  color: var(--status-warn);
}

/* Speed-card-specific rules (moved verbatim from DashboardView.vue). */
.speed-trend {
  font-size: 1.2rem;
  font-weight: 700;
  letter-spacing: 1px;
}

.speed-trend.trend-up {
  color: var(--status-ok);
  text-shadow: 0 0 10px rgb(var(--green-rgb) / calc(0.7 * var(--glow-alpha)));
}

.speed-trend.trend-down {
  color: var(--status-fault);
  text-shadow: 0 0 10px rgb(var(--red-rgb) / calc(0.7 * var(--glow-alpha)));
}

.speed-trend.trend-stable {
  color: var(--status-warn);
  text-shadow: 0 0 10px rgb(var(--yellow-rgb) / calc(0.7 * var(--glow-alpha)));
}

@media (max-width: 768px) {
  .metric-value {
    font-size: 1.6rem;
  }

  .card-content {
    padding: 1rem;
  }
}

@media (max-width: 480px) {
  .metric-value {
    font-size: 1.4rem;
  }
}
</style>
