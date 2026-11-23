<template>
  <div class="estop" :data-state="phase">
    <!--
      Safety state is announced: role="alert" for a latch or an unconfirmed
      stop, role="status" while the request is in flight.
    -->
    <div
      v-if="phase === 'failed'"
      class="estop-banner estop-banner--fault estop-alarm"
      role="alert"
      data-testid="estop-unconfirmed"
    >
      <span class="estop-banner-text">
        <strong>Stop not confirmed.</strong> The mower did not answer. Press E-STOP again.
      </span>
    </div>
    <div
      v-else-if="phase === 'latched'"
      class="estop-banner estop-banner--fault estop-alarm"
      role="alert"
      data-testid="estop-latched"
    >
      <span class="estop-banner-text"><strong>E-stop latched.</strong> Drive and blades are held off.</span>
      <button
        type="button"
        class="estop-clear"
        data-testid="estop-clear"
        :disabled="clearing"
        @click="requestClear"
      >
        {{ clearing ? 'Clearing…' : 'Clear E-stop' }}
      </button>
      <StopUnconfirmedBanner
        v-if="tractor.stopUnconfirmed"
        class="estop-unconfirmed"
        compact
        :outputs="tractor.stopUnconfirmedFor"
        :detail="tractor.stopUnconfirmedDetail"
      />
      <div
        v-else-if="tractor.estopPartial"
        class="estop-problem"
        role="alert"
        data-testid="estop-partial"
      >
        <p class="estop-problem-title"><strong>Stop not fully confirmed.</strong></p>
        <p>{{ tractor.estopPartial }}</p>
      </div>
      <!-- Why the clear was refused and what to do. Stays until dismissed, cleared or retried. -->
      <div v-if="problem" class="estop-problem" data-testid="estop-clear-problem">
        <div class="estop-problem-head">
          <p class="estop-problem-title"><strong>{{ problem.title }}</strong></p>
          <button
            type="button"
            class="estop-dismiss"
            data-testid="estop-clear-dismiss"
            @click="problem = null"
          >
            Dismiss
          </button>
        </div>
        <ul v-if="problem.steps.length" class="estop-problem-steps">
          <li v-for="step in problem.steps" :key="step">{{ step }}</li>
        </ul>
        <details v-if="problem.extra.length || problem.detail" class="estop-problem-more">
          <summary>More detail</summary>
          <p v-for="line in problem.extra" :key="line">{{ line }}</p>
          <p v-if="problem.detail" class="estop-problem-detail">The mower said: “{{ problem.detail }}”</p>
        </details>
      </div>
    </div>
    <div v-else-if="phase === 'sending'" class="estop-banner" role="status">
      <span class="estop-banner-text">Sending stop…</span>
    </div>
    <!-- Not latched, but a stop (revoke, stop-engine, a neutral that escalated) did not land. -->
    <div v-else-if="phase === 'unconfirmed'" class="estop-banner estop-banner--fault">
      <StopUnconfirmedBanner
        class="estop-unconfirmed"
        compact
        :outputs="tractor.stopUnconfirmedFor"
        :detail="tractor.stopUnconfirmedDetail"
      />
    </div>

    <!-- Never disabled: not while busy, not while disconnected, not while latched. -->
    <button
      type="button"
      class="estop-button"
      data-estop
      data-testid="estop-button"
      aria-label="Emergency stop"
      :aria-describedby="phase === 'idle' ? undefined : 'estop-state'"
      @click="trigger"
    >
      <svg
        class="estop-icon"
        viewBox="0 0 24 24"
        aria-hidden="true"
        focusable="false"
      >
        <path
          d="M8.3 2h7.4L22 8.3v7.4L15.7 22H8.3L2 15.7V8.3z"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linejoin="round"
        />
        <path
          d="M7.5 12h9"
          stroke="currentColor"
          stroke-width="2.4"
          stroke-linecap="round"
        />
      </svg>
      <span class="estop-label">E-STOP</span>
    </button>
    <span id="estop-state" class="visually-hidden">{{ stateText }}</span>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import { useTractorStore } from '@/stores/tractor'
import { useConfirmStore } from '@/stores/confirm'
import { useToastStore } from '@/stores/toast'
import { describeApiFailure } from '@/utils/apiError'
import { CLEAR_BLOCKER_WORDS } from '@/utils/tractorInterlocks'
import StopUnconfirmedBanner from '@/components/tractor/StopUnconfirmedBanner.vue'

const tractor = useTractorStore()
const confirm = useConfirmStore()
const toast = useToastStore()
const clearing = ref(false)

// An unconfirmed stop outranks everything: the operator must not read a latch
// the backend never acknowledged.
const phase = computed<'failed' | 'sending' | 'latched' | 'unconfirmed' | 'idle'>(() => {
  if (tractor.estopRequest === 'failed') return 'failed'
  if (tractor.estopRequest === 'sending') return 'sending'
  if (tractor.estopLatched === true) return 'latched'
  if (tractor.stopUnconfirmed) return 'unconfirmed'
  return 'idle'
})

const stateText = computed(() => {
  if (phase.value === 'failed') return 'Stop not confirmed'
  if (phase.value === 'sending') return 'Sending stop'
  if (phase.value === 'latched') return 'Emergency stop is latched'
  if (phase.value === 'unconfirmed') return 'Stop not confirmed'
  return ''
})

async function trigger() {
  try {
    await tractor.emergencyStop()
  } catch {
    // Shown by the "Stop not confirmed" alert above; nothing else to do here.
  }
}

/**
 * Why a clear was refused, in the operator's terms. The backend answers 503
 * while the tractor is disabled in config and 409 while a tilt or obstacle
 * interlock is still active; both carry a `detail` that is shown verbatim too.
 */
interface ClearProblem {
  title: string
  /** What to do, short enough to stay on screen in the dock. */
  steps: string[]
  /** The rest of the explanation, folded away. */
  extra: string[]
  detail: string | null
}
const problem = ref<ClearProblem | null>(null)

function explainRefusal(error: unknown): ClearProblem {
  const f = describeApiFailure(error)
  if (f.kind === 'no-answer') {
    return {
      title: 'E-stop not cleared: no answer from the mower.',
      steps: ['The latch is still set. Check the link, then try Clear E-stop again.'],
      extra: [],
      detail: null,
    }
  }
  if (f.kind === 'rate-limited') {
    return {
      title: 'E-stop not cleared: too many requests.',
      steps: [`Wait ${f.retryAfterS} s, then try Clear E-stop again.`],
      extra: [],
      detail: f.detail,
    }
  }
  if (f.status === 503) {
    return {
      title: 'E-stop not cleared: the tractor is disabled in config.',
      steps: [
        'Set enabled: true in config/tractor.yaml and restart the backend, then clear again. The latch is kept across a restart.',
      ],
      extra: ['The backend will not clear the latch while config/tractor.yaml has enabled: false.'],
      detail: f.detail,
    }
  }
  if (f.status === 409) {
    // "Cannot clear: interlock still active (tilt_detected, obstacle_detected)"
    const names = /\(([^)]*)\)/.exec(f.detail ?? '')?.[1]?.split(',').map((n) => n.trim()).filter(Boolean) ?? []
    return {
      title: 'E-stop not cleared: an interlock is still active.',
      steps: names.map((n) => `Still active: ${CLEAR_BLOCKER_WORDS[n] ?? n}.`),
      extra: [
        'Make the machine safe, then try Clear E-stop again. The latch cannot be cleared under an active interlock.',
      ],
      detail: f.detail,
    }
  }
  return {
    title: `E-stop not cleared${f.detail ? '' : `: refused (HTTP ${f.status})`}.`,
    steps: [],
    extra: [],
    detail: f.detail,
  }
}

async function requestClear() {
  const ok = await confirm.ask({
    title: 'Clear the emergency stop?',
    message:
      'Check that people, pets and obstacles are clear of the mower. Clearing releases the latch; the mower stays unauthorised until you authorise it again, and a paused mission stays paused until you resume it.',
    confirmLabel: 'Clear E-stop',
    cancelLabel: 'Keep latched',
    danger: true,
  })
  if (!ok) return
  problem.value = null
  clearing.value = true
  try {
    const result = await tractor.clearEmergency()
    if (result?.status === 'rejected') {
      problem.value = { title: 'E-stop not cleared.', steps: [], extra: [], detail: result.reason }
    } else {
      toast.show(
        'E-stop cleared. The mower is not authorised: authorise it on Manual Control. A paused mission needs an explicit resume.',
        'success',
        7000
      )
    }
  } catch (e: unknown) {
    problem.value = explainRefusal(e)
  } finally {
    clearing.value = false
  }
}
</script>

<style scoped>
.estop {
  display: contents;
}

.estop-button {
  grid-area: estop;
  /* One fixed box, whatever the font, the status pills or the stop state. A button
     that changes size or position while it loads, or when a pill unfolds, can miss
     a thumb and is never "stable" to a test (Orbitron swapping in took it from 115
     to 130 px wide). The label is clipped to the box, not allowed to grow it. */
  align-self: end;
  justify-self: end;
  box-sizing: border-box;
  width: 132px;
  height: var(--touch-estop);
  overflow: hidden;
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: var(--space-sm);
  padding: 0 var(--space-sm);
  background: var(--status-fault);
  color: var(--text-on-accent);
  border: 2px solid var(--text-on-accent);
  outline: 2px solid var(--status-fault);
  border-radius: var(--radius-md);
  font-family: var(--font-display);
  font-size: 1.05rem;
  font-weight: 800;
  letter-spacing: var(--tracking-wide);
  cursor: pointer;
  touch-action: manipulation;
  -webkit-tap-highlight-color: transparent;
  box-shadow: 0 0 20px rgb(var(--red-rgb) / calc(0.6 * var(--glow-alpha)));
  transition: transform var(--dur-fast) var(--ease-out);
}

.estop-button:hover {
  box-shadow: 0 0 32px rgb(var(--red-rgb) / calc(0.9 * var(--glow-alpha)));
}

.estop-button:active {
  transform: scale(0.97);
}

.estop-button:focus-visible {
  outline: 3px solid var(--text);
  outline-offset: 3px;
}

.estop-icon {
  width: 26px;
  height: 26px;
  flex: none;
}

.estop-banner {
  grid-area: banner;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: var(--space-sm) var(--space-md);
  padding: var(--space-sm) var(--space-md);
  border: 1px solid var(--border-signal);
  border-radius: var(--radius-sm);
  background: var(--surface-0);
  color: var(--text);
  font-family: var(--font-mono);
  font-size: var(--text-label);
}

.estop-banner--fault {
  border: 2px solid var(--status-fault);
  background: color-mix(in srgb, var(--status-fault) 18%, var(--surface-0));
}

.estop-banner-text strong {
  text-transform: uppercase;
  letter-spacing: var(--tracking-label);
}

/* The one continuous alarm in the system, and only while something is wrong. */
.estop-alarm {
  animation: emergencyFlash 1s ease-in-out infinite;
}

@keyframes emergencyFlash {
  0%, 100% { box-shadow: 0 0 10px rgb(var(--red-rgb) / calc(0.5 * var(--glow-alpha))); border-color: var(--status-fault); }
  50% { box-shadow: 0 0 28px rgb(var(--red-rgb) / var(--glow-alpha)); border-color: var(--text); }
}

.estop-clear {
  min-height: var(--touch-min);
  padding: 0 var(--space-md);
  background: var(--surface-0);
  color: var(--text);
  border: 2px solid var(--text);
  border-radius: var(--radius-md);
  font: inherit;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: var(--tracking-label);
  cursor: pointer;
  touch-action: manipulation;
}

.estop-clear:hover:not(:disabled) {
  background: var(--text);
  color: var(--text-on-accent);
}

.estop-clear:disabled {
  opacity: 0.6;
  cursor: progress;
}

.estop-problem {
  flex: 1 1 100%;
  display: flex;
  flex-direction: column;
  gap: var(--space-xs);
  /* The dock must never take over a phone screen: scroll inside it instead. */
  max-height: 30vh;
  overflow-y: auto;
  padding: var(--space-sm) var(--space-md);
  border: 1px solid var(--text);
  border-radius: var(--radius-sm);
  background: var(--surface-0);
  font-family: var(--font-sans);
  overflow-wrap: anywhere;
}
.estop-unconfirmed {
  flex: 1 1 100%;
  max-height: 30vh;
  overflow-y: auto;
}
.estop-problem p { margin: 0; }
.estop-problem-steps { margin: 0; padding-left: var(--space-lg); }
.estop-problem-detail { color: var(--text-muted); font-size: var(--text-small); }
.estop-problem-more summary {
  display: flex;
  align-items: center;
  min-height: var(--touch-min);
  cursor: pointer;
  color: var(--text-muted);
}
.estop-problem-more p { margin: 0 0 var(--space-xs); }
.estop-problem-head { display: flex; align-items: flex-start; justify-content: space-between; gap: var(--space-sm); }
.estop-problem-head .estop-problem-title { flex: 1; min-width: 0; }
.estop-dismiss {
  flex: none;
  min-height: var(--touch-min);
  padding: 0 var(--space-md);
  background: transparent;
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  font: inherit;
  cursor: pointer;
  touch-action: manipulation;
}

@media (max-width: 480px) {
  .estop-button {
    width: 124px;
    font-size: 0.95rem;
    letter-spacing: 1px;
  }
}
</style>
