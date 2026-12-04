<template>
  <PanelCard title="Power (INA3221)" title-id="power-title" :tone="null">
    <template #badge>
      <StatusBadge :tone="headline.tone" :text="headline.text" prefix="Battery channel" :stale="headline.stale" />
    </template>

    <p class="t-text">
      Battery voltage and current are measured on channel 3. Channels 1 and 2 have nothing wired to them. A
      charge percentage anywhere else in the dashboard is estimated from voltage: there is no coulomb counter.
    </p>

    <div v-if="error" class="t-alert" data-tone="fault" role="alert" data-testid="power-error">
      <p class="t-alert__lead">{{ error.text }}</p>
      <p v-if="data" class="t-text">The readings below are the last ones received, {{ receivedText }} ago.</p>
      <button type="button" class="t-btn" data-testid="power-retry" @click="emit('retry')">Retry</button>
    </div>

    <div v-if="!data && !error" class="t-skeleton" role="status" aria-live="polite">
      <span class="visually-hidden">Reading the power channels…</span>
    </div>

    <table v-if="data" class="channels" data-testid="power-table">
      <caption class="visually-hidden">INA3221 power channels</caption>
      <thead>
        <tr>
          <th scope="col">Channel</th>
          <th scope="col">State</th>
          <th scope="col">Voltage</th>
          <th scope="col">Current</th>
          <th scope="col">Power</th>
          <th scope="col">Reading age</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="row.channel.channel" :data-testid="`power-ch-${row.channel.channel}`">
          <th scope="row" data-label="Channel">
            {{ row.channel.channel }}
            <span class="t-muted">{{ row.channel.role === 'battery' ? 'battery' : 'unused' }}</span>
          </th>
          <td data-label="State">
            <StatusBadge :tone="row.view.tone" :text="row.view.text" :stale="row.view.stale" prefix="Channel state" />
          </td>
          <template v-if="hasValues(row.channel)">
            <td data-label="Voltage">{{ formatNumber(row.channel.voltage_v, 2, 'V') }}</td>
            <td data-label="Current">{{ formatNumber(row.channel.current_a, 2, 'A') }}</td>
            <td data-label="Power">{{ formatNumber(row.channel.power_w, 1, 'W') }}</td>
            <td data-label="Reading age" :class="{ 'is-stale': row.view.stale }">
              {{ row.view.ageS === null ? 'not reported' : `${row.view.ageS.toFixed(1)} s` }}<span v-if="row.view.stale"> (held, not live)</span>
            </td>
          </template>
          <td v-else class="why" colspan="4" :data-testid="`power-ch-${row.channel.channel}-why`">
            <NotAvailable
              compact
              :kind="row.channel.state === 'unused' ? 'not-wired' : 'not-available'"
              what="Reading"
              :reason="row.channel.detail ?? 'No reading, and the backend gave no reason.'"
              :action="row.channel.role === 'battery' ? 'Check the power sensor wiring and that the Pi I2C bus is enabled.' : null"
            />
          </td>
        </tr>
      </tbody>
    </table>
  </PanelCard>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed } from 'vue'
import type { PowerChannel, PowerChannels } from '@/types/controllers'
import { formatNumber, powerChannelView, type Badge, type PowerChannelView } from '@/utils/controllerView'
import { formatAge } from '@/utils/freshness'
import type { PowerError } from '@/stores/power'
import PanelCard from './PanelCard.vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{
  data: PowerChannels | null
  error: PowerError | null
  /** seconds since the last good report arrived */
  receivedAgeS: number | null
}>()
const emit = defineEmits<{ retry: [] }>()

const rows = computed<Array<{ channel: PowerChannel; view: PowerChannelView }>>(() =>
  (props.data?.channels ?? []).map((channel) => ({
    channel,
    view: powerChannelView(channel, props.receivedAgeS ?? 0, props.data?.simulated === true),
  }))
)

// A channel with a state that carries values shows them; unused/unavailable show their reason instead.
const hasValues = (c: PowerChannel) => c.state === 'real' || c.state === 'simulated'

const receivedText = computed(() => (props.receivedAgeS === null ? 'a while' : formatAge(props.receivedAgeS * 1000)))

const headline = computed<Badge & { stale: boolean }>(() => {
  const battery = rows.value.find((r) => r.channel.role === 'battery')
  if (!battery) {
    return { tone: 'unknown', text: props.error ? 'Unknown' : 'No data', short: 'Unknown', stale: true }
  }
  return { ...battery.view, stale: battery.view.stale || props.error !== null }
})
</script>

<style scoped>
.channels {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
.channels th,
.channels td {
  padding: var(--space-sm);
  text-align: left;
  vertical-align: top;
  border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.15);
}
.channels thead th {
  color: var(--text-muted);
  font-size: var(--text-small);
  text-transform: uppercase;
  letter-spacing: var(--tracking-label);
}
.why {
  color: var(--text-muted);
  overflow-wrap: anywhere;
}
.is-stale {
  color: var(--status-warn);
}

/* A phone has no room for six columns: each channel becomes a labelled block. */
@media (max-width: 640px) {
  .channels thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
  }
  .channels,
  .channels tbody,
  .channels tr,
  .channels th,
  .channels td {
    display: block;
  }
  .channels tr {
    padding: var(--space-sm) 0;
    border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.25);
  }
  .channels th,
  .channels td {
    border: 0;
    padding: var(--space-xs) 0;
  }
  .channels td[data-label]::before {
    content: attr(data-label) ': ';
    color: var(--text-muted);
  }
  .channels td.why::before {
    content: none;
  }
}
</style>
