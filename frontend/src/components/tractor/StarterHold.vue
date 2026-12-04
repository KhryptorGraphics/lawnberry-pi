<template>
  <section class="card starter" aria-labelledby="starter-title" data-testid="starter-card">
    <div class="card-header head">
      <h3 id="starter-title">Start engine</h3>
      <span class="badge" :class="engineBadge.cls" data-testid="engine-badge">{{ engineBadge.text }}</span>
    </div>
    <div class="card-body">
      <p class="note" data-testid="starter-note">
        Starting needs a person at the mower with both levers in PARK (the mower's own interlock). The
        software cannot park the levers.
      </p>

      <button
        ref="btn"
        type="button"
        class="hold"
        :class="{ 'is-held': crank.held.value, 'is-cranking': crank.cranking.value }"
        :disabled="!!blockReason"
        :aria-pressed="crank.held.value"
        aria-keyshortcuts="Space Enter"
        :aria-describedby="describedBy"
        data-testid="starter-hold"
        @pointerdown="onPointerDown"
        @lostpointercapture="endPointer('cancel')"
        @keydown="onKeyDown"
        @keyup="onKeyUp"
        @blur="onBlur"
        @contextmenu.prevent
        @click.prevent
      >
        <span class="hold-label">{{ holdLabel }}</span>
        <span v-if="crank.cranking.value" class="hold-sub tabular">
          {{ crank.elapsedS.value.toFixed(1) }} s of {{ maxText }} s
        </span>
      </button>

      <div
        v-if="crank.cranking.value"
        class="meter"
        role="progressbar"
        aria-label="Crank time used"
        :aria-valuemin="0"
        :aria-valuemax="crank.maxCrankS.value ?? 5"
        :aria-valuenow="Math.min(crank.elapsedS.value, crank.maxCrankS.value ?? 5)"
        :aria-valuetext="`${crank.elapsedS.value.toFixed(1)} of ${maxText} seconds`"
        data-testid="crank-meter"
      >
        <span class="meter-fill" :style="{ width: meterWidth }" />
      </div>

      <p id="starter-howto" class="hint">
        Press and keep holding. A tap cranks for an instant and stops. Letting go, sliding off the button,
        leaving this page or losing the link stops the starter at once.
      </p>

      <p id="starter-live" class="sr-only" role="status">{{ liveAnnouncement }}</p>

      <ul
        v-if="startBlockers.length"
        id="starter-blockers"
        class="blockers"
        data-testid="starter-blockers"
      >
        <li v-for="row in startBlockers" :key="row.id" :data-testid="`starter-blocker-${row.id}`">
          <strong>{{ row.label }}: not met.</strong> {{ row.short }}
        </li>
      </ul>
      <p
        v-else-if="lockReason"
        id="starter-lock"
        class="blocked"
        data-testid="starter-lock"
      >
        {{ lockReason }}
      </p>

      <p
        v-if="crank.rejection.value && !crank.restLeftS.value"
        class="refusal"
        role="alert"
        data-testid="starter-refusal"
      >
        The mower refused to crank: {{ crank.rejection.value }}
      </p>
      <p
        v-if="crank.restLeftS.value"
        class="rest tabular"
        role="status"
        data-testid="starter-rest"
      >
        Starter resting: {{ crank.restLeftS.value.toFixed(1) }} s until the next crank is allowed.
      </p>
      <p
        v-if="crank.failure.value"
        class="refusal"
        role="alert"
        data-testid="starter-failure"
      >
        {{ crank.failure.value }}
      </p>

      <p v-if="lastCrankText" class="last tabular" data-testid="starter-last">{{ lastCrankText }}</p>

      <div class="engine-off">
        <button
          type="button"
          class="btn btn-secondary"
          :disabled="engineOffBusy"
          data-testid="engine-off"
          aria-describedby="engine-off-note"
          @click="$emit('engine-off')"
        >
          Mark engine off
        </button>
        <NotAvailable
          id="engine-off-note"
          compact
          kind="not-wired"
          what="Engine-kill output"
          reason="This releases the starter, drops the blade and marks the engine off here only. Nothing can stop the engine from software."
          action="Stop the real engine at the mower."
        />
        <p
          v-if="engineOffMessage"
          class="refusal"
          role="alert"
          data-testid="engine-off-refusal"
        >
          {{ engineOffMessage }}
        </p>
      </div>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import { useHoldToCrank, type CrankApi } from '@/composables/useHoldToCrank'
import {
  tractorStarterKeepalive,
  tractorStarterStart,
  tractorStarterStop,
} from '@/services/api'
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { useTractorStore } from '@/stores/tractor'
import type { CrankEndReason, TractorState } from '@/types/control'
import type { InterlockRow } from '@/utils/tractorInterlocks'

const props = defineProps<{
  state: TractorState | null
  /** A hard lock (disabled in config, E-stop, not authorised, stale link). null: none. */
  lockReason: string | null
  /** Unmet interlocks that stop cranking. */
  startBlockers: InterlockRow[]
  engineOffBusy?: boolean
  engineOffMessage?: string | null
}>()
defineEmits<{ 'engine-off': [] }>()

const tractor = useTractorStore()

const api: CrankApi = {
  start: () => tractorStarterStart(),
  keepalive: (id, timeoutMs) => tractorStarterKeepalive(id, timeoutMs),
  stop: (opts) => tractorStarterStop(opts),
}

const blockReason = computed<string | null>(
  () =>
    props.lockReason ??
    (props.startBlockers[0] ? `${props.startBlockers[0].label}: not met.` : null)
)
const lockWhen = computed(() => blockReason.value)

const crank = useHoldToCrank({ api, lockWhen, onReply: (reply) => tractor.applyStarterReply(reply) })

const btn = ref<HTMLButtonElement | null>(null)

// --- pointer ---------------------------------------------------------------
// One pointer owns the hold. A touch pointerdown is captured implicitly, which
// would hide the finger sliding off the button, so the capture is released and
// the position is hit-tested on every move as well.
let activePointer: number | null = null

function inside(x: number, y: number): boolean {
  const r = btn.value?.getBoundingClientRect()
  if (!r || (r.width === 0 && r.height === 0)) return true // not laid out (jsdom)
  return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom
}

function onPointerDown(event: PointerEvent) {
  if (activePointer !== null) return // a second finger never takes over the hold
  if (event.pointerType === 'mouse' && event.button !== 0) return
  if (blockReason.value) return
  activePointer = event.pointerId
  try {
    btn.value?.releasePointerCapture(event.pointerId)
  } catch {
    /* not captured */
  }
  window.addEventListener('pointermove', onPointerMove)
  window.addEventListener('pointerup', onPointerUp)
  window.addEventListener('pointercancel', onPointerCancel)
  crank.press()
}

function onPointerMove(event: PointerEvent) {
  if (event.pointerId !== activePointer) return
  if (event.pointerType === 'mouse' && event.buttons === 0) return endPointer('release')
  if (!inside(event.clientX, event.clientY)) endPointer('leave')
}
function onPointerUp(event: PointerEvent) {
  if (event.pointerId === activePointer) endPointer('release')
}
function onPointerCancel(event: PointerEvent) {
  if (event.pointerId === activePointer) endPointer('cancel')
}

function endPointer(cause: 'release' | 'cancel' | 'leave') {
  if (activePointer === null) return
  activePointer = null
  window.removeEventListener('pointermove', onPointerMove)
  window.removeEventListener('pointerup', onPointerUp)
  window.removeEventListener('pointercancel', onPointerCancel)
  crank.release(cause)
}

// --- keyboard --------------------------------------------------------------
// Space or Enter held is the same hold as a pressed button. Key repeat is
// ignored (it is not a new press), and keyup, or leaving the button, ends it.
function onKeyDown(event: KeyboardEvent) {
  if (event.key !== ' ' && event.key !== 'Enter' && event.key !== 'Spacebar') return
  event.preventDefault()
  if (event.repeat || blockReason.value) return
  crank.press()
}
function onKeyUp(event: KeyboardEvent) {
  if (event.key !== ' ' && event.key !== 'Enter' && event.key !== 'Spacebar') return
  event.preventDefault()
  crank.release('release')
}
function onBlur() {
  // Focus left the button: a key hold ends. A pointer hold ends via the window
  // handlers instead, so a blur caused by the press itself must not stop it.
  if (activePointer === null) crank.release('blur')
}

onBeforeUnmount(() => {
  activePointer = null
  window.removeEventListener('pointermove', onPointerMove)
  window.removeEventListener('pointerup', onPointerUp)
  window.removeEventListener('pointercancel', onPointerCancel)
})

// --- display ---------------------------------------------------------------
const maxText = computed(() => (crank.maxCrankS.value ?? 5).toFixed(1))
const meterWidth = computed(() => {
  const max = crank.maxCrankS.value ?? 5
  return `${Math.min(100, (crank.elapsedS.value / max) * 100).toFixed(1)}%`
})

const holdLabel = computed(() => {
  if (crank.cranking.value) return 'CRANKING: KEEP HOLDING'
  if (crank.starting.value) return 'STARTING…'
  if (blockReason.value) return 'CANNOT CRANK'
  return 'HOLD TO CRANK'
})

const describedBy = computed(
  () =>
    ['starter-note', 'starter-howto', props.startBlockers.length ? 'starter-blockers' : props.lockReason ? 'starter-lock' : null]
      .filter(Boolean)
      .join(' ')
)

const engineBadge = computed<{ text: string; cls: string }>(() => {
  const s = props.state
  if (!s) return { text: 'UNKNOWN', cls: 'badge-off' }
  if (s.emergency_stop_active) return { text: 'E-STOP', cls: 'badge-estop' }
  if (s.cranking || s.engine === 'starting') return { text: 'CRANKING', cls: 'badge-on' }
  if (s.engine === 'running') return { text: 'RUNNING (ASSUMED)', cls: 'badge-on' }
  return { text: 'OFF', cls: 'badge-off' }
})

const END_WORDS: Record<CrankEndReason, string> = {
  released: 'released by you',
  keepalive_timeout: 'the mower stopped hearing the hold signal',
  max_time: 'the maximum crank time was reached',
  emergency_stop: 'the E-stop latched',
  interlock: 'an interlock dropped it (revoked, a lever moved or the blade came on)',
  stop_engine: 'the engine was marked off',
  too_short: 'released too soon: a tap, so the engine was not marked running',
  revoked: 'authorisation was revoked',
  shutdown: 'the backend was shutting down',
}

const lastCrankText = computed(() => {
  const s = props.state
  if (!s || crank.cranking.value || !s.crank_id) return ''
  const reason = s.crank_end_reason ?? crank.endReason.value
  const dur = typeof s.last_crank_s === 'number' ? s.last_crank_s : null
  if (dur === null && !reason) return ''
  const how = reason ? END_WORDS[reason] : 'ended'
  return `Last crank: ${dur === null ? '' : `${dur.toFixed(1)} s, `}${how}.`
})

// Announce changes of phase, not the running clock.
const liveAnnouncement = computed(() => {
  if (crank.cranking.value) return 'Cranking. Keep holding.'
  if (crank.starting.value) return 'Starting.'
  if (crank.failure.value) return crank.failure.value
  if (crank.rejection.value) return `Not cranking: ${crank.rejection.value}`
  return ''
})
</script>

<style scoped>
.head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-sm); flex-wrap: wrap; }
.head h3 { margin: 0; font-size: var(--text-heading); color: var(--accent-green); }
.badge { padding: 0.25rem 0.6rem; border-radius: var(--radius-sm); font-size: 0.75rem; font-weight: 700; }
.badge-on { background: rgb(var(--mint-rgb) / 0.2); color: var(--accent-green); border: 1px solid var(--accent-green); }
.badge-off { background: var(--surface-2); color: var(--text-muted); border: 1px solid var(--border-strong); }
.badge-estop { background: rgb(var(--danger-rgb) / 0.2); color: var(--status-fault-text); border: 1px solid var(--danger); }
.note { color: var(--text); font-size: var(--text-label); margin-bottom: var(--space-md); }
.hint { color: var(--text-muted); font-size: var(--text-label); margin: var(--space-sm) 0; }
.tabular { font-variant-numeric: tabular-nums; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }

.hold {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: var(--space-xs);
  width: 100%;
  min-height: 84px;
  padding: var(--space-md);
  border: 2px solid var(--accent-green);
  border-radius: var(--radius-md);
  background: var(--accent-green);
  color: var(--text-on-accent);
  font-family: var(--font-sans);
  font-size: 1.15rem;
  font-weight: 800;
  letter-spacing: 1px;
  cursor: pointer;
  /* A press-and-hold must not scroll, select, zoom or open a callout. */
  touch-action: none;
  user-select: none;
  -webkit-user-select: none;
  -webkit-touch-callout: none;
  transition: background-color var(--dur-fast) ease, border-color var(--dur-fast) ease;
}
.hold:focus-visible { outline: 3px solid var(--text); outline-offset: 3px; }
.hold.is-held { background: var(--warning); border-color: var(--warning); }
.hold:disabled {
  background: var(--surface-2);
  border: 2px dashed var(--border-strong);
  color: var(--text-muted);
  cursor: not-allowed;
}
.hold-sub { font-size: 1rem; font-weight: 600; }

.meter { height: 10px; margin-top: var(--space-sm); border-radius: var(--radius-sm); background: var(--border-strong); overflow: hidden; }
.meter-fill { display: block; height: 100%; background: var(--warning); }

.blockers { list-style: none; padding: 0; margin: var(--space-sm) 0; display: flex; flex-direction: column; gap: var(--space-sm); }
.blockers li { padding: var(--space-sm) var(--space-md); border: 1px solid var(--danger); border-radius: var(--radius-sm); background: rgb(var(--danger-rgb) / 0.1); font-size: var(--text-label); overflow-wrap: anywhere; }
.blocked { color: var(--text); font-size: var(--text-label); margin: var(--space-sm) 0; padding: var(--space-sm) var(--space-md); border: 1px dashed var(--border-strong); border-radius: var(--radius-sm); }
.refusal { margin: var(--space-sm) 0; padding: var(--space-sm) var(--space-md); border: 1px solid var(--danger); border-radius: var(--radius-sm); background: rgb(var(--danger-rgb) / 0.12); font-size: var(--text-label); overflow-wrap: anywhere; }
.rest { margin: var(--space-sm) 0; padding: var(--space-sm) var(--space-md); border: 1px solid var(--warning); border-radius: var(--radius-sm); background: rgb(var(--amber-rgb) / 0.12); font-size: var(--text-label); }
.last { color: var(--text-muted); font-size: var(--text-label); margin: var(--space-sm) 0; }
.engine-off { margin-top: var(--space-md); padding-top: var(--space-md); border-top: 1px solid var(--border-strong); }
@media (max-width: 480px) {
  .engine-off .btn { margin-bottom: 0; }
}
@media (prefers-reduced-motion: reduce) {
  .hold { transition: none; }
}
</style>
