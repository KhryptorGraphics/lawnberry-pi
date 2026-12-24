<template>
  <section
    class="card return-home"
    :class="{ 'return-home--live': returning }"
    aria-labelledby="return-home-title"
    data-testid="return-home"
  >
    <div class="card-header"><h2 id="return-home-title">Return to Home</h2></div>
    <div class="card-body">
      <p class="hint">
        Drives to the Home saved on the map, blade off, round the exclusion zones, and stops there. Only this button
        starts it: a finished mission, a low battery or rain leave the mower where it is.
      </p>
      <!-- Held, it does not drive: the backend's "Driving to Home" must not stand above the hold. -->
      <p
        v-if="run && run.state !== 'none'"
        class="notice"
        :class="{ 'notice--warn': run.state === 'stopped' }"
        role="status"
        data-testid="return-home-state"
      >
        <strong>{{ STATE_WORDS[run.state] ?? run.state }}.</strong>
        {{ hold ? `Leg ${run.leg} of ${run.legs}, blade off.` : run.detail }}
        <template v-if="run.ended_at">({{ new Date(run.ended_at).toLocaleTimeString() }})</template>
      </p>
      <p
        v-if="hold"
        class="notice"
        :class="hold.cause === 'sensor' ? 'notice--fault' : 'notice--warn'"
        :role="hold.cause === 'sensor' ? 'alert' : 'status'"
        data-testid="return-home-hold"
      >
        <strong>{{ HOLD_TITLE }}</strong> {{ holdText(hold) }}
      </p>
      <p
        v-if="error || unreadable"
        class="notice notice--fault"
        role="alert"
        data-testid="return-home-error"
      >
        {{ error || unreadable }}
      </p>
      <div class="buttons">
        <button
          class="btn btn-primary"
          :disabled="busy || returning || !!missions.startRefusal"
          :aria-describedby="missions.startRefusal ? 'return-home-why' : undefined"
          data-testid="return-home-start"
          @click="start"
        >
          Return to Home…
        </button>
        <button
          class="btn btn-danger"
          :disabled="!!run && !returning"
          data-testid="return-home-stop"
          @click="stop"
        >
          Stop
        </button>
      </div>
      <p
        v-if="missions.startRefusal"
        id="return-home-why"
        class="hint"
        data-testid="return-home-why"
      >
        {{ missions.startRefusal }}
      </p>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { getNavigationStatus, returnToHome, stopAutonomous } from '@/services/api'
import { useConfirmStore } from '@/stores/confirm'
import { useMissionStore } from '@/stores/mission'
import type { ObstacleHold, ReturnHomeRun } from '@/types/control'
import { failureMessage } from '@/utils/apiError'
import { HOLD_TITLE, holdText } from '@/utils/missionText'

const STATE_WORDS: Record<string, string> = {
  returning: 'Returning',
  arrived: 'Arrived',
  stopped: 'Stopped on the way',
}
const POLL_MS = 1500

const confirm = useConfirmStore()
const missions = useMissionStore()
const run = ref<ReturnHomeRun | null>(null)
const hold = ref<ObstacleHold | null>(null)
const error = ref<string | null>(null)
const unreadable = ref<string | null>(null)
const busy = ref(false)
const returning = computed(() => run.value?.state === 'returning')
let timer: number | null = null

async function refresh() {
  try {
    const status = await getNavigationStatus()
    run.value = status?.return_home ?? null
    hold.value = status?.obstacle_hold?.run === 'return_home' ? status.obstacle_hold : null
    unreadable.value = null
  } catch (e) {
    // An old "returning" or "arrived" must not stand as if it were now.
    run.value = null
    hold.value = null
    unreadable.value = failureMessage(e, 'Whether the mower is returning cannot be read')
  }
}

async function start() {
  if (busy.value) return
  busy.value = true
  try {
    const agreed = await confirm.ask({
      title: 'Return to Home?',
      message:
        'The mower will drive to the Home on the map by itself, with the blade off. Check that people, pets and obstacles are clear along the way.',
      confirmLabel: 'Drive to Home',
      cancelLabel: 'Stay here',
      danger: true,
    })
    if (!agreed) return
    error.value = null
    const result = await returnToHome()
    if (result?.status !== 'returning') error.value = result?.detail ?? 'The mower refused.'
    await refresh()
  } catch (e) {
    error.value = failureMessage(e, 'Return to Home not started')
  } finally {
    busy.value = false
  }
}

async function stop() {
  error.value = null
  try {
    await stopAutonomous()
    await refresh()
  } catch (e) {
    error.value = failureMessage(e, 'Stop')
  }
}

onMounted(() => {
  void refresh()
  timer = window.setInterval(() => void refresh(), POLL_MS)
})
onUnmounted(() => {
  if (timer !== null) window.clearInterval(timer)
})
</script>

<style scoped>
.return-home { margin-bottom: 0; }
/* As a running mission's panel: on a phone the Stop of a running return comes first. */
@media (max-width: 899px) {
  .return-home--live { order: -1; }
}
.return-home h2 { margin: 0; font-size: var(--text-heading); color: var(--accent-green); }
.hint { color: var(--text-muted); font-size: var(--text-label); margin: 0 0 var(--space-sm); }
.notice {
  margin: 0 0 var(--space-sm);
  padding: var(--space-sm) var(--space-md);
  border: 1px solid var(--accent-green);
  border-radius: var(--radius-sm);
  font-size: var(--text-label);
  overflow-wrap: anywhere;
}
.notice--warn { border-color: var(--warning); background: rgb(var(--amber-rgb) / 0.12); }
.notice--fault { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.12); }
.buttons { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-sm); margin-bottom: var(--space-sm); }
.buttons .btn { width: 100%; margin-bottom: 0; }
</style>
