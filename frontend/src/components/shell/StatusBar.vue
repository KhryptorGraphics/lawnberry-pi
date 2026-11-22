<template>
  <ul class="status-pills" aria-label="System status">
    <li class="pill" :data-tone="link.tone" data-testid="status-link">
      <span class="dot" aria-hidden="true" />
      <span class="pill-key">Link</span>
      <span class="pill-value">{{ link.text }}</span>
    </li>
    <!-- Simulated and real must never be confusable: SIM is a filled, hatched
         magenta block; real hardware is a plain outline; unknown is dashed. -->
    <li class="pill"
        :class="`pill--${dataMode}`"
        :data-tone="mode.tone"
        data-testid="status-mode"
    >
      <span class="pill-key">Data</span>
      <span class="pill-value"><span class="long">{{ mode.text }}</span><span class="short">{{ mode.short }}</span></span>
    </li>
    <li class="pill"
        :data-tone="estop.tone"
        :class="{ 'pill--solid': estop.tone === 'fault' }"
        data-testid="status-estop"
    >
      <span class="pill-key"><span class="long">E-stop</span><span class="short">Stop</span></span>
      <span class="pill-value">{{ estop.text }}</span>
    </li>
    <li
      class="pill"
      :data-tone="feed.tone"
      :class="{ 'pill--stale': freshness.state !== 'live' }"
      data-testid="status-freshness"
    >
      <span class="pill-key">
        <template v-if="freshness.state === 'stale'">Stale</template>
        <template v-else><span class="long">Telemetry</span><span class="short">Feed</span></template>
      </span>
      <span class="pill-value tabular">{{ feed.text }}<span v-if="freshness.state === 'stale'" class="long">&nbsp;old</span></span>
    </li>
  </ul>
  <!-- Announce changes of state, not every tick of the age counter. -->
  <span class="visually-hidden" role="status" aria-live="polite">{{ announcement }}</span>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { ConnectionStatus } from '@/types/system'
import type { DataMode } from '@/stores/system'
import type { Freshness } from '@/utils/freshness'

type Tone = 'ok' | 'warn' | 'fault' | 'unknown' | 'sim' | 'signal'

const props = defineProps<{
  connection: ConnectionStatus
  dataMode: DataMode
  /** true latched, false clear, null not known */
  estopLatched: boolean | null
  freshness: Freshness
}>()

const link = computed<{ text: string; tone: Tone }>(() => {
  if (props.connection === 'connected') return { text: 'Live', tone: 'ok' }
  if (props.connection === 'connecting') return { text: 'Connecting', tone: 'warn' }
  return { text: 'Down', tone: 'fault' }
})

const mode = computed<{ text: string; short: string; tone: Tone }>(() => {
  if (props.dataMode === 'sim') return { text: 'Simulated', short: 'Simulated', tone: 'sim' }
  if (props.dataMode === 'real') return { text: 'Real hardware', short: 'Real HW', tone: 'signal' }
  return { text: 'Unknown', short: 'Unknown', tone: 'unknown' }
})

const estop = computed<{ text: string; tone: Tone }>(() => {
  if (props.estopLatched === true) return { text: 'Latched', tone: 'fault' }
  if (props.estopLatched === false) return { text: 'Clear', tone: 'ok' }
  return { text: 'Unknown', tone: 'unknown' }
})

const feed = computed<{ text: string; tone: Tone }>(() => {
  if (props.freshness.state === 'live') return { text: props.freshness.label, tone: 'ok' }
  if (props.freshness.state === 'stale') return { text: props.freshness.label, tone: 'warn' }
  return { text: 'No data', tone: 'unknown' }
})

const announcement = computed(() => {
  const parts = [`Link ${link.value.text}`, `data ${mode.value.text}`, `E-stop ${estop.value.text}`]
  if (props.freshness.state === 'stale') parts.push('telemetry is stale')
  if (props.freshness.state === 'none') parts.push('no telemetry')
  return parts.join(', ')
})
</script>

<style scoped>
.status-pills {
  grid-area: status;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-xs) var(--space-sm);
  min-width: 0;
  margin: 0;
  padding: 0;
  list-style: none;
  font-family: var(--font-mono);
  font-size: var(--text-small);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: var(--tracking-label);
}

.pill {
  --tone: var(--status-unknown);
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 28px;
  padding: 2px 12px;
  color: var(--text);
  background: rgb(var(--cyan-rgb) / 0.05);
  border: 1px solid var(--tone);
  clip-path: polygon(5px 0, 100% 0, calc(100% - 5px) 100%, 0 100%);
  white-space: nowrap;
}

.pill[data-tone='ok'] { --tone: var(--status-ok); }
.pill[data-tone='warn'] { --tone: var(--status-warn); }
.pill[data-tone='fault'] { --tone: var(--status-fault); }
.pill[data-tone='signal'] { --tone: var(--signal-cyan); }
.pill[data-tone='sim'] { --tone: var(--status-sim); }

.pill-key {
  color: var(--text-muted);
}

.pill-value {
  color: var(--tone);
}

.pill[data-tone='fault'] .pill-value {
  color: var(--status-fault-text);
}

.dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--tone);
  box-shadow: 0 0 8px rgb(var(--cyan-rgb) / 0);
}

/* SIM: filled and hatched so it reads at a glance and without colour vision. */
.pill--sim {
  border-width: 2px;
  background:
    repeating-linear-gradient(
      135deg,
      rgb(0 0 0 / 0.12) 0 6px,
      transparent 6px 12px
    ),
    var(--status-sim);
}

.pill--sim .pill-key,
.pill--sim .pill-value {
  color: var(--text-on-accent);
  font-weight: 800;
}

.pill--unknown {
  border-style: dashed;
}

.pill--solid {
  background: color-mix(in srgb, var(--status-fault) 22%, var(--surface-0));
  border-width: 2px;
}

/* Stale data must look stale. */
.pill--stale {
  border-style: dashed;
}

.pill--stale .pill-value {
  opacity: 0.75;
}

.short {
  display: none;
}

/* Phones: a 2 x 2 block beside the E-stop, with the short labels. */
@media (max-width: 480px) {
  .status-pills {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-xs);
    font-size: 0.68rem;
    letter-spacing: 0;
  }

  .pill {
    padding: 2px 6px;
    gap: 4px;
    clip-path: none;
    border-radius: var(--radius-sm);
    overflow: hidden;
  }

  .long {
    display: none;
  }

  .short {
    display: inline;
  }

  .pill--sim .pill-key,
  .pill--real .pill-key {
    display: none;
  }

  .dot {
    width: 8px;
    height: 8px;
    flex: none;
  }
}
</style>
