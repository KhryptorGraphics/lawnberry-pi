<template>
  <div class="schedules-card">
    <!-- Recurring Schedules: no backend route -->
    <div class="card">
      <div class="card-header">
        <h3>Recurring Schedules</h3>
      </div>
      <div class="card-body">
        <p class="empty-state" data-testid="schedules-unavailable">
          Not available. The backend has no schedule endpoint and nothing starts a job on a timetable, so there
          is nothing to list or edit here. Start jobs by hand from the Current Jobs or Zones tab.
        </p>
      </div>
    </div>

    <!-- Weather: what the backend reports, nothing invented -->
    <div class="card">
      <div class="card-header">
        <h3>Current Conditions</h3>
      </div>
      <div class="card-body">
        <p
          v-if="weatherError"
          class="note"
          role="alert"
          data-testid="weather-error"
        >
          {{ weatherError }}
        </p>
        <div class="conditions-grid">
          <div class="condition-item">
            <div class="condition-label">Weather</div>
            <div class="condition-value" data-testid="weather-value">{{ weatherText }}</div>
          </div>

          <div class="condition-item">
            <div class="condition-label">Mowing advice</div>
            <div class="condition-value" :class="adviceClass" data-testid="advice-value">{{ adviceText }}</div>
            <div v-if="advice?.reasons?.length" class="condition-detail">{{ advice.reasons.join(', ') }}</div>
          </div>

          <div class="condition-item">
            <div class="condition-label">Ground conditions</div>
            <div class="condition-value">Not measured</div>
            <div class="condition-detail">No rain or soil sensor reports to the backend.</div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'

// Presentational card for the "Scheduling" tab. State lives in PlanningView.vue.
const props = defineProps<{
  weather: { temperature_c: number | null; humidity_percent: number | null } | null
  advice: { advice: string; reasons: string[] } | null
  weatherError: string | null
  temperatureUnit: string
  weatherTemperatureDisplay: string
}>()

const weatherText = computed(() => {
  const w = props.weather
  if (!w || w.temperature_c === null) return 'No reading'
  const humidity = w.humidity_percent === null ? '' : `, ${Math.round(w.humidity_percent)}% humidity`
  return `${props.weatherTemperatureDisplay}${props.temperatureUnit}${humidity}`
})

const ADVICE_WORDS: Record<string, string> = {
  proceed: 'Proceed',
  'insufficient-data': 'Not enough sensor data',
}
const adviceText = computed(() =>
  props.advice ? (ADVICE_WORDS[props.advice.advice] ?? props.advice.advice) : 'No advice yet'
)
const adviceClass = computed(() => (props.advice?.advice === 'proceed' ? 'condition-good' : 'condition-warn'))
</script>

<style scoped>
.card {
  background: var(--secondary-dark);
  border: 1px solid var(--primary-light);
  border-radius: 8px;
  margin-bottom: 1rem;
}
.card-header {
  background: var(--primary-dark);
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--primary-light);
  border-radius: 8px 8px 0 0;
}
.card-header h3 { margin: 0; color: var(--accent-green); font-size: 1.25rem; }
.card-body { padding: 1.5rem; }
.empty-state { color: var(--text-muted); margin: 0; }
.note { margin: 0 0 1rem; padding: 0.5rem 0.75rem; border: 1px solid var(--warning); border-radius: 4px; background: rgb(var(--amber-rgb) / 0.12); }
.conditions-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr)); gap: 1rem; }
.condition-item { background: var(--primary-dark); padding: 1rem; border-radius: 4px; border: 1px solid var(--primary-light); }
.condition-label { color: var(--text-muted); font-size: 0.875rem; margin-bottom: 0.25rem; }
.condition-value { font-weight: 600; margin-bottom: 0.25rem; overflow-wrap: anywhere; }
.condition-detail { color: var(--text-muted); font-size: 0.875rem; }
.condition-good { color: var(--accent-green); }
.condition-warn { color: var(--warning); }
</style>
