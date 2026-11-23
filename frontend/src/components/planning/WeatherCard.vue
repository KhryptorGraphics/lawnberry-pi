<template>
  <section class="t-panel" aria-labelledby="weather-title" data-testid="weather-card">
    <header class="t-panel__head">
      <h2 id="weather-title" class="t-panel__title">Weather</h2>
      <span
        v-if="weather?.available && weather.simulated"
        class="sim-tag"
        data-tone="sim"
        data-testid="weather-simulated"
      >
        Simulated
      </span>
    </header>
    <div class="t-panel__body">
      <p
        v-if="error"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="weather-error"
      >
        {{ error }}
        <button type="button" class="t-btn" @click="load">Retry</button>
      </p>
      <p v-else-if="!weather" class="t-muted t-text" role="status">Reading the weather from the mower…</p>
      <template v-else-if="weather.available !== true">
        <NotAvailable
          kind="not-available"
          what="Weather"
          :reason="weather.reason || 'The backend gives no reason.'"
          action="Check that the environmental sensor is connected and read by the backend."
          data-testid="weather-unavailable"
        />
      </template>
      <template v-else>
        <dl v-if="rows.length" class="t-kv" data-testid="weather-readings">
          <template v-for="row in rows" :key="row.label">
            <dt>{{ row.label }}</dt>
            <dd>{{ row.value }}</dd>
          </template>
          <template v-if="advice?.available === true">
            <dt>Mowing advice</dt>
            <dd data-testid="advice-value">{{ ADVICE_WORDS[advice.advice] ?? advice.advice }}</dd>
          </template>
        </dl>
        <p v-else class="t-text" data-testid="weather-none">The weather source answered with no reading.</p>
        <p v-if="weather.simulated" class="t-muted t-small t-text">
          These values come from the simulated sensor, not from the mower.
        </p>
      </template>
      <p v-if="weather?.provides_note" class="t-muted t-small t-text" data-testid="weather-note">
        {{ weather.provides_note }}<template v-if="!weather.provides?.rain && !weather.provides?.wind"> Schedules cannot skip for rain or wind.</template>
      </p>
    </div>
  </section>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed, onMounted, ref } from 'vue'
import { storeToRefs } from 'pinia'
import { useApiService } from '@/services/api'
import { usePreferencesStore } from '@/stores/preferences'
import { failureMessage } from '@/utils/apiError'

// GET /weather/current = WeatherService.annotate(): the reading plus what it can claim.
interface Weather {
  available?: boolean
  reason?: string | null
  simulated?: boolean
  temperature_c?: number | null
  humidity_percent?: number | null
  pressure_hpa?: number | null
  provides?: Partial<Record<'temperature' | 'humidity' | 'pressure' | 'rain' | 'wind' | 'forecast', boolean>>
  provides_note?: string
}

const api = useApiService()
const preferences = usePreferencesStore()
preferences.ensureInitialized()
const { unitSystem } = storeToRefs(preferences)

const weather = ref<Weather | null>(null)
const advice = ref<{ advice: string; available?: boolean } | null>(null)
const error = ref<string | null>(null)

const ADVICE_WORDS: Record<string, string> = { proceed: 'Proceed', 'insufficient-data': 'Not enough sensor data' }
const one = new Intl.NumberFormat(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 })

// Only what `provides` says the source gives.
const rows = computed(() => {
  const w = weather.value
  if (!w?.provides) return []
  const out: Array<{ label: string; value: string }> = []
  if (w.provides.temperature && w.temperature_c != null) {
    const f = unitSystem.value === 'imperial'
    out.push({ label: 'Temperature', value: `${one.format(f ? (w.temperature_c * 9) / 5 + 32 : w.temperature_c)} ${f ? '°F' : '°C'}` })
  }
  if (w.provides.humidity && w.humidity_percent != null)
    out.push({ label: 'Humidity', value: `${Math.round(w.humidity_percent)} %` })
  if (w.provides.pressure && w.pressure_hpa != null)
    out.push({ label: 'Pressure', value: `${Math.round(w.pressure_hpa)} hPa` })
  return out
})

async function load() {
  error.value = null
  try {
    const [current, planning] = await Promise.all([
      api.get<Weather>('/api/v2/weather/current'),
      api.get<{ advice: string; available?: boolean }>('/api/v2/weather/planning-advice').catch(() => null),
    ])
    weather.value = current.data && typeof current.data === 'object' ? current.data : {}
    advice.value = planning?.data?.advice ? planning.data : null
  } catch (e) {
    error.value = failureMessage(e, 'Weather not read')
  }
}

onMounted(load)
</script>

<style scoped>
.sim-tag {
  padding: 0 var(--space-sm);
  border: 1px solid var(--tone);
  border-radius: var(--radius-sm);
  background:
    repeating-linear-gradient(135deg, color-mix(in srgb, var(--void-black) 18%, transparent) 0 6px, transparent 6px 12px),
    color-mix(in srgb, var(--status-sim) 22%, var(--surface-0));
  font-size: var(--text-small);
  font-weight: 700;
  letter-spacing: var(--tracking-label);
  text-transform: uppercase;
}
.t-alert .t-btn {
  margin-left: var(--space-sm);
}
</style>
