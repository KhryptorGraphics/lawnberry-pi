<template>
  <ul id="status-pills" class="status-pills" aria-label="System status">
    <li v-if="shown('link')" class="pill" :data-tone="link.tone" data-testid="status-link">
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
    <li
      class="pill"
      :data-tone="estop.tone"
      :class="{ 'pill--solid': estop.tone === 'fault', 'pill--wide': stopUnconfirmed }"
      data-testid="status-estop"
    >
      <span class="pill-key"><span class="long">E-stop</span><span class="short">Stop</span></span>
      <span class="pill-value">{{ estop.text }}</span>
    </li>
    <!-- The controller link: a state of the dual-controller failover, and a way
         into the page that explains it. -->
    <li
      v-if="shown('controllers')"
      class="pill pill--interactive"
      :class="{ 'pill--solid': ctl.tone === 'fault', 'pill--stale': ctl.stale && ctl.tone !== 'fault' }"
      :data-tone="ctl.tone"
      data-testid="status-controllers"
    >
      <router-link
        to="/controllers"
        class="pill-link"
        :aria-label="`Controllers: ${ctl.text}. Open the controllers page.`"
      >
        <span class="pill-key"><span class="long">Controllers</span><span class="short">Ctrl</span></span>
        <span class="pill-value"><span class="long">{{ ctl.text }}</span><span class="short">{{ ctl.short }}</span></span>
      </router-link>
    </li>
    <li
      v-if="shown('feed')"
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
    <!-- Shown only while there is something to do or something wrong, so they never fold
         and take no room when all is well. Each is the way into the page that explains it. -->
    <li v-if="dueCount > 0" class="pill pill--interactive" data-tone="warn" data-testid="status-due">
      <router-link
        to="/planning"
        class="pill-link"
        :aria-label="`${dueCount} mowing ${dueCount === 1 ? 'reminder is' : 'reminders are'} due. Open planning.`"
      >
        <span class="pill-key">Mow</span>
        <span class="pill-value tabular">Due {{ dueCount }}</span>
      </router-link>
    </li>
    <li v-if="faultCount > 0" class="pill pill--interactive pill--solid" data-tone="fault" data-testid="status-diag">
      <router-link
        to="/diagnostics"
        class="pill-link"
        :aria-label="`${faultCount} ${faultCount === 1 ? 'service reports' : 'services report'} a fault${diagNames.length ? `: ${diagNames.join(', ')}` : ''}. Open diagnostics.`"
      >
        <span class="pill-key"><span class="long">Diagnostics</span><span class="short">Diag</span></span>
        <span class="pill-value tabular">{{ faultCount }} fault{{ faultCount === 1 ? '' : 's' }}</span>
      </router-link>
    </li>
    <!-- Phone only, and only while something nominal can fold: never the E-stop,
         never the Data pill, never anything that is not ok. -->
    <li v-if="layout.foldable.length" class="pill pill--interactive pill--more" data-tone="signal">
      <button
        type="button"
        class="pill-link pill-button"
        data-testid="status-more"
        :aria-expanded="expanded"
        aria-controls="status-pills"
        :aria-label="moreLabel"
        @click="expanded = !expanded"
      >
        {{ expanded ? 'Hide' : `Status +${layout.foldable.length}` }}
      </button>
    </li>
  </ul>
  <!-- Announce changes of state, not every tick of the age counter. -->
  <span class="visually-hidden" role="status" aria-live="polite">{{ announcement }}</span>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import type { ConnectionStatus } from '@/types/system'
import type { DataMode } from '@/stores/system'
import type { Freshness } from '@/utils/freshness'
import type { LinkSummary } from '@/utils/controllerView'
import { layoutPills, type PillId } from '@/utils/statusBarLayout'
import { useMediaQuery } from '@/composables/useMediaQuery'

type Tone = 'ok' | 'warn' | 'fault' | 'unknown' | 'sim' | 'signal'

const props = withDefaults(
  defineProps<{
    connection: ConnectionStatus
    dataMode: DataMode
    /** true latched, false clear, null not known */
    estopLatched: boolean | null
    /** A stop that did not land on every output: the pill says so, whatever the latch. */
    stopUnconfirmed?: boolean
    freshness: Freshness
    /** The controller-link summary; null where the shell has none (the pill then reads No data). */
    controllers?: LinkSummary | null
    /** Open "due" mowing reminders; the pill exists only while there is one. */
    dueCount?: number
    /** Services the diagnostics summary reports as faulted; null = not known (no pill). */
    diagFaults?: number | null
    diagNames?: string[]
  }>(),
  { controllers: null, stopUnconfirmed: false, dueCount: 0, diagFaults: null, diagNames: () => [] }
)
const faultCount = computed(() => props.diagFaults ?? 0)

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
  if (props.stopUnconfirmed) return { text: 'Unconfirmed', tone: 'fault' }
  if (props.estopLatched === true) return { text: 'Latched', tone: 'fault' }
  if (props.estopLatched === false) return { text: 'Clear', tone: 'ok' }
  return { text: 'Unknown', tone: 'unknown' }
})

const feed = computed<{ text: string; tone: Tone }>(() => {
  if (props.freshness.state === 'live') return { text: props.freshness.label, tone: 'ok' }
  if (props.freshness.state === 'stale') return { text: props.freshness.label, tone: 'warn' }
  return { text: 'No data', tone: 'unknown' }
})

const NO_DATA: LinkSummary = {
  id: 'no-data',
  tone: 'unknown',
  text: 'No data',
  short: 'No data',
  stale: true,
  simulated: false,
}
const ctl = computed<LinkSummary>(() => props.controllers ?? NO_DATA)

// --- phone layout: what folds behind "Status" --------------------------------
// Same breakpoint as the 2-column grid in the styles below.
const narrow = useMediaQuery('(max-width: 480px)')
const expanded = ref(false)
const layout = computed(() =>
  layoutPills(
    [
      { id: 'link', tone: link.value.tone },
      { id: 'data', tone: mode.value.tone },
      { id: 'estop', tone: estop.value.tone },
      { id: 'controllers', tone: ctl.value.tone },
      { id: 'feed', tone: feed.value.tone },
    ],
    { narrow: narrow.value, expanded: expanded.value }
  )
)
const shown = (id: PillId) => layout.value.shown.includes(id)

const PILL_NAME: Record<PillId, string> = {
  link: 'Link',
  data: 'Data',
  estop: 'E-stop',
  controllers: 'Controllers',
  feed: 'Telemetry',
}
const moreLabel = computed(() => {
  const names = layout.value.foldable.map((id) => PILL_NAME[id]).join(', ')
  return expanded.value ? 'Hide the other status items' : `Show ${layout.value.foldable.length} more status items (${names}). None needs attention.`
})

const announcement = computed(() => {
  const parts = [`Link ${link.value.text}`, `data ${mode.value.text}`, `E-stop ${estop.value.text}`]
  if (ctl.value.id !== 'no-data') parts.push(`controllers ${ctl.value.text}`)
  if (props.freshness.state === 'stale') parts.push('telemetry is stale')
  if (props.freshness.state === 'none') parts.push('no telemetry')
  if (props.dueCount > 0) parts.push(`${props.dueCount} mowing ${props.dueCount === 1 ? 'reminder' : 'reminders'} due`)
  if (faultCount.value > 0) parts.push(`${faultCount.value} service ${faultCount.value === 1 ? 'fault' : 'faults'}`)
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

/* SIM: filled and hatched so it reads at a glance and without colour vision.
   The Data pill and a simulated controller link both wear it. */
.pill[data-tone='sim'] {
  border-width: 2px;
  background:
    repeating-linear-gradient(
      135deg,
      color-mix(in srgb, var(--void-black) 12%, transparent) 0 6px,
      transparent 6px 12px
    ),
    var(--status-sim);
}

.pill[data-tone='sim'] .pill-key,
.pill[data-tone='sim'] .pill-value {
  color: var(--text-on-accent);
  font-weight: 800;
}

.pill--unknown,
.pill[data-tone='unknown'] {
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

/* An interactive pill: the link or button fills it and carries the focus ring. */
.pill--interactive {
  padding: 0;
}

.pill-link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  align-self: stretch;
  min-height: 28px;
  padding: 2px 12px;
  color: inherit;
  font: inherit;
  letter-spacing: inherit;
  text-transform: inherit;
  text-decoration: none;
  background: none;
  border: 0;
  cursor: pointer;
}

/* clip-path would cut an outset ring off, so the ring goes inside (as the nav links do). */
.pill-link:focus-visible {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: -3px;
}

.pill-link:hover {
  background: rgb(var(--cyan-rgb) / 0.12);
}

.pill-button {
  color: var(--signal-cyan);
}

.short {
  display: none;
}

/* A finger needs 44 px. The bar grows a little rather than shrink the target. */
@media (pointer: coarse) {
  .pill-link {
    min-height: var(--touch-min);
  }
}

/* Phones: a 2 x 2 block beside the E-stop, with the short labels. */
@media (max-width: 480px) {
  /* "Unconfirmed" does not fit half the block, and it is the one thing to read: full width. */
  .pill--wide {
    grid-column: 1 / -1;
  }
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

  .pill--interactive {
    padding: 0;
  }

  .pill-link {
    flex: 1;
    min-width: 0;
    padding: 2px 6px;
    gap: 4px;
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
