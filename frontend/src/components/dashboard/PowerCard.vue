<template>
  <div class="retro-card power-card" :class="{ 'power-card--held': reading.held }">
    <div class="card-header">
      <h4>POWER SYSTEM</h4>
      <StatusBadge :tone="reading.tone" :text="reading.text" prefix="Battery reading" :stale="reading.held" />
    </div>
    <div class="card-content power-content">
      <!-- No reading is not zero: the card says so and why, instead of 0.0% and 0.0V. -->
      <div v-if="!reading.available" class="no-reading" data-testid="battery-unavailable">
        <p class="no-reading__lead">No battery reading.</p>
        <p class="no-reading__detail">{{ reading.detail }}</p>
      </div>
      <template v-else>
        <div class="battery-panel">
          <div class="battery-shell">
            <span class="battery-percentage" data-testid="battery-percentage">{{ batteryLevelDisplay }}%</span>
          </div>
          <div class="battery-terminal" />
          <p class="battery-caption" data-testid="battery-estimate">Estimated from voltage</p>
        </div>
        <div class="power-metrics">
          <div class="metric-line">
            <span class="metric-label">Battery Voltage</span>
            <span class="metric-value" data-testid="battery-voltage">{{ batteryVoltageDisplay }}V</span>
          </div>
          <div class="metric-line">
            <span class="metric-label">Battery Current</span>
            <span class="metric-value">{{ batteryCurrentDisplay }}A</span>
          </div>
          <div class="metric-line">
            <span class="metric-label">Battery Power</span>
            <span class="metric-value">{{ batteryPowerDisplay }}W</span>
          </div>
          <div class="metric-line">
            <span class="metric-label">Battery State</span>
            <span class="metric-value">{{ batteryChargeStateDisplay }}</span>
          </div>
        </div>
        <p v-if="reading.detail" class="reading-note" data-testid="battery-note">{{ reading.detail }}</p>
      </template>
    </div>
  </div>
</template>

<script setup lang="ts">
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import type { Tone } from '@/utils/controllerView'

// What the card knows about the reading itself: is there one, how far to trust
// it, and when there is none, why. The percentage is always an estimate from
// voltage (the backend has no coulomb counter), and says so on the card.
export interface BatteryReading {
  available: boolean
  tone: Tone
  text: string
  /** Why there is no reading, or a caveat about the one shown. */
  detail: string | null
  /** The numbers are a held last reading, not live. */
  held: boolean
}

defineProps<{
  reading: BatteryReading
  batteryLevelDisplay: string
  batteryVoltageDisplay: string
  batteryCurrentDisplay: string
  batteryPowerDisplay: string
  batteryChargeStateDisplay: string
}>()
</script>

<style scoped>
/*
 * Shared card-shell primitives (.card-header, .card-content, indicators,
 * .metric-value) are duplicated here from DashboardView.vue
 * rather than left there, since Vue's scoped CSS only stamps the parent's
 * scope-id onto a child component's ROOT element — nested elements inside
 * this template (card-header, card-content, metric-value spans) need their
 * own copy of these rules to render identically. Keep in sync with
 * DashboardView.vue if either changes.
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

/* Power-card-specific rules (moved verbatim from DashboardView.vue). */
.power-card .power-content {
  display: flex;
  align-items: stretch;
  gap: 1.5rem;
  flex-wrap: wrap;
}

.battery-panel {
  position: relative;
  width: 160px;
  height: 70px;
  border: 2px solid rgb(var(--cyan-rgb) / 0.6);
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(0, 20, 40, 0.6);
  box-shadow: inset 0 0 20px rgb(var(--cyan-rgb) / calc(0.2 * var(--glow-alpha)));
}

.battery-shell {
  position: relative;
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 6px;
  background: linear-gradient(135deg, rgb(var(--cyan-rgb) / 0.1), rgba(0, 100, 150, 0.3));
}

.battery-shell::after {
  content: '';
  position: absolute;
  inset: 6px;
  border-radius: 4px;
  background: rgb(var(--cyan-rgb) / 0.08);
}

.battery-percentage {
  position: relative;
  font-size: 1.8rem;
  font-weight: 700;
  color: var(--signal-cyan);
  z-index: 1;
  text-shadow: 0 0 12px rgb(var(--cyan-rgb) / calc(0.7 * var(--glow-alpha)));
}

.battery-terminal {
  position: absolute;
  right: -14px;
  top: 50%;
  transform: translateY(-50%);
  width: 12px;
  height: 24px;
  background: rgb(var(--cyan-rgb) / 0.6);
  border-radius: 3px;
  box-shadow: 0 0 12px rgb(var(--cyan-rgb) / calc(0.5 * var(--glow-alpha)));
}

.power-metrics {
  flex: 1;
  min-width: 200px;
  display: grid;
  gap: 0.6rem;
}

.power-metrics .metric-line {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.9rem;
  letter-spacing: 1px;
}

.power-metrics .metric-label {
  color: rgb(var(--cyan-rgb) / 0.7);
  text-transform: uppercase;
}

.power-metrics .metric-value {
  color: var(--status-warn);
  font-weight: 600;
  font-size: 1.25rem;
}

/* Held reading: the numbers stay, dimmed, so they cannot pass for live. */
.power-card--held .power-metrics,
.power-card--held .battery-panel {
  opacity: 0.6;
}

.battery-caption {
  position: absolute;
  top: calc(100% + 4px);
  left: 0;
  margin: 0;
  font-size: var(--text-small);
  letter-spacing: 0.5px;
  color: var(--text-muted);
  white-space: nowrap;
  text-transform: uppercase;
}

.power-card .battery-panel {
  margin-bottom: 1.5rem;
}

.no-reading {
  flex: 1;
  min-width: 0;
  padding: var(--space-sm) var(--space-md);
  border: 1px dashed var(--status-unknown);
  border-radius: var(--radius-md);
  color: var(--text);
}

.no-reading__lead {
  margin: 0 0 var(--space-xs);
  font-weight: 700;
}

.no-reading__detail,
.reading-note {
  margin: 0;
  overflow-wrap: anywhere;
}

.reading-note {
  flex-basis: 100%;
  color: var(--text-muted);
  font-size: var(--text-small);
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
