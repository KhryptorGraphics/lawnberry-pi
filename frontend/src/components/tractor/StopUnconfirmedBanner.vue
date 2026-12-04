<template>
  <div
    class="t-alert stop-unconfirmed"
    :class="{ 'stop-unconfirmed--compact': compact }"
    data-tone="fault"
    role="alert"
    data-testid="stop-unconfirmed"
  >
    <p class="t-alert__lead">
      Stop not confirmed<template v-if="words.length">
        for: {{ words.join(', ') }}</template>.
    </p>
    <p class="stop-unconfirmed__line">
      Treat the mower as still live. Drive, throttle, blade-on and the starter are locked until the stop lands.
    </p>
    <!-- The backend's own sentence, as it sent it. -->
    <p v-if="detail && !compact" class="stop-unconfirmed__detail" data-testid="stop-unconfirmed-detail">{{ detail }}</p>
    <p class="stop-unconfirmed__retry" data-testid="stop-unconfirmed-retry">
      <span class="stop-unconfirmed__dot" aria-hidden="true" />
      The mower is re-sending neutral every second<template v-if="ageS !== null">; last report {{ ageS.toFixed(1) }} s ago</template>.
      Press E-STOP again if this does not clear. If it stays, stop the mower at the machine.
    </p>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{
    /** Backend output ids still unconfirmed: left_lever, right_lever, throttle, ... */
    outputs?: string[]
    /** The stop_confirmed interlock's own sentence. */
    detail?: string | null
    /** Seconds since the mower last reported. */
    ageS?: number | null
    compact?: boolean
  }>(),
  { outputs: () => [], detail: null, ageS: null, compact: false }
)

const words = computed(() => props.outputs.map((id) => id.replace(/_/g, ' ')))
</script>

<style scoped>
.stop-unconfirmed {
  display: grid;
  gap: var(--space-xs);
  border-width: 2px;
  font-family: var(--font-sans);
  font-size: var(--text-body);
  text-transform: none;
  letter-spacing: normal;
  animation: stopUnconfirmedPulse 1s ease-in-out infinite;
}
.stop-unconfirmed p {
  margin: 0;
}
.stop-unconfirmed--compact {
  font-size: var(--text-label);
  padding: var(--space-xs) var(--space-sm);
}
.stop-unconfirmed__detail {
  color: var(--text-muted);
  overflow-wrap: anywhere;
}
.stop-unconfirmed__retry {
  display: flex;
  align-items: baseline;
  gap: var(--space-sm);
}
.stop-unconfirmed__dot {
  flex: none;
  width: 10px;
  height: 10px;
  margin-top: 0.3em;
  border-radius: 50%;
  background: var(--status-fault);
  animation: stopUnconfirmedBlink 1s steps(2, start) infinite;
}
@keyframes stopUnconfirmedBlink {
  to { visibility: hidden; }
}
/* A state that is wrong NOW may flash (the E-stop dock does); it stops for a reduced-motion user,
   and the words and the border carry it. */
@keyframes stopUnconfirmedPulse {
  0%, 100% { border-color: var(--status-fault); }
  50% { border-color: var(--text); }
}
@media (prefers-reduced-motion: reduce) {
  .stop-unconfirmed,
  .stop-unconfirmed__dot {
    animation: none;
  }
}
</style>
