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
    </div>
    <div v-else-if="phase === 'sending'" class="estop-banner" role="status">
      <span class="estop-banner-text">Sending stop…</span>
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
      <svg class="estop-icon"
           viewBox="0 0 24 24"
           aria-hidden="true"
           focusable="false"
      >
        <path d="M8.3 2h7.4L22 8.3v7.4L15.7 22H8.3L2 15.7V8.3z"
              fill="none"
              stroke="currentColor"
              stroke-width="2"
              stroke-linejoin="round"
        />
        <path d="M7.5 12h9"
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

const tractor = useTractorStore()
const confirm = useConfirmStore()
const toast = useToastStore()
const clearing = ref(false)

// An unconfirmed stop outranks everything: the operator must not read a latch
// the backend never acknowledged.
const phase = computed<'failed' | 'sending' | 'latched' | 'idle'>(() => {
  if (tractor.estopRequest === 'failed') return 'failed'
  if (tractor.estopRequest === 'sending') return 'sending'
  if (tractor.estopLatched === true) return 'latched'
  return 'idle'
})

const stateText = computed(() => {
  if (phase.value === 'failed') return 'Stop not confirmed'
  if (phase.value === 'sending') return 'Sending stop'
  if (phase.value === 'latched') return 'Emergency stop is latched'
  return ''
})

async function trigger() {
  try {
    await tractor.emergencyStop()
  } catch {
    // Shown by the "Stop not confirmed" alert above; nothing else to do here.
  }
}

async function requestClear() {
  const ok = await confirm.ask({
    title: 'Clear the emergency stop?',
    message:
      'Check that people, pets and obstacles are clear of the mower. Clearing releases the latch; the mower stays unauthorised until you authorise it again.',
    confirmLabel: 'Clear E-stop',
    cancelLabel: 'Keep latched',
    danger: true,
  })
  if (!ok) return
  clearing.value = true
  try {
    const result = await tractor.clearEmergency()
    if (result?.status === 'rejected') {
      toast.show(`E-stop not cleared: ${result.reason}`, 'error', 6000)
    }
  } catch (e: unknown) {
    const detail = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
    toast.show(detail ? `E-stop not cleared: ${detail}` : 'E-stop not cleared: no answer from the mower.', 'error', 6000)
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
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: var(--space-sm);
  min-height: var(--touch-estop);
  min-width: 132px;
  padding: 0 var(--space-md);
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

@media (max-width: 480px) {
  .estop-button {
    min-width: 112px;
    padding: 0 var(--space-sm);
    font-size: 0.95rem;
    letter-spacing: 1px;
  }
}
</style>
