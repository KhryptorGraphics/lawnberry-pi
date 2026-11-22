<template>
  <div
    v-if="check.state !== 'ok'"
    class="tilt-warning"
    :class="`tilt-warning--${dialect}`"
    role="status"
    data-testid="tilt-warning"
    :data-state="check.state"
  >
    <span class="tilt-warning__tag">Not active</span>
    <div class="tilt-warning__text">
      <p class="tilt-warning__headline">{{ check.headline }}</p>
      <p>Nothing will stop the mower rolling over. Keep it off slopes.</p>
      <details class="tilt-warning__why">
        <summary>Why</summary>
        <p>{{ sentence(check.detail) }}</p>
      </details>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { checkTilt } from '@/utils/tilt'

// A persistent, static statement that tilt protection cannot act. It never
// animates (only the E-stop does) and cannot be dismissed: the condition is a
// property of today's hardware, not an event. `dialect` picks the token set of
// the page it sits on (Controllers: Terminal, Tractor: Ready Room).
const props = withDefaults(
  defineProps<{
    roll: number | null
    pitch: number | null
    dialect?: 'terminal' | 'ready-room'
    /**
     * The backend's own verdict (TractorState.tilt_protection_active), when it sends one.
     * It wins over the client's reading of roll and pitch: true means a fresh reading, false means
     * a rollover will not drop the blade. null / undefined: the backend did not say, so the
     * client checks roll and pitch itself.
     */
    protectionActive?: boolean | null
    /** The backend's sentence for why it is inactive (TiltStatus.detail). */
    backendDetail?: string | null
  }>(),
  { dialect: 'terminal', protectionActive: null, backendDetail: null }
)

// The backend's `detail` is a fragment ("tilt sensor not reading — ..."): make it a sentence.
const sentence = (text: string) => {
  const t = text.trim()
  return t ? t.charAt(0).toUpperCase() + t.slice(1) : t
}

const check = computed(() => {
  if (props.protectionActive === true) return { state: 'ok' as const }
  if (props.protectionActive === false) {
    return {
      state: 'backend' as const,
      headline: 'Tilt protection is not active on this hardware.',
      detail: `${(props.backendDetail ?? 'The tilt sensor is not producing a reading').trim().replace(/[.\s]+$/, '')}. The IMU driver does not read the sensor yet, so a rollover will not drop the blade.`,
    }
  }
  return checkTilt(props.roll, props.pitch)
})
</script>

<style scoped>
.tilt-warning {
  display: flex;
  gap: var(--space-md);
  align-items: flex-start;
  padding: var(--space-md);
  color: var(--text);
  border: 2px solid var(--tilt-tone);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--tilt-tone) 14%, var(--surface-0));
  overflow-wrap: anywhere;
}
.tilt-warning--terminal {
  --tilt-tone: var(--status-fault);
}
.tilt-warning--ready-room {
  --tilt-tone: var(--danger);
}
.tilt-warning__tag {
  flex: none;
  padding: 2px var(--space-sm);
  color: var(--text-on-accent);
  background: var(--tilt-tone);
  border-radius: var(--radius-sm);
  font-size: var(--text-small);
  font-weight: 800;
  letter-spacing: var(--tracking-label);
  text-transform: uppercase;
}
.tilt-warning__text {
  display: grid;
  gap: var(--space-xs);
  min-width: 0;
}
.tilt-warning__text p {
  margin: 0;
}
.tilt-warning__headline {
  font-weight: 800;
}
.tilt-warning__why summary {
  display: flex;
  align-items: center;
  min-height: var(--touch-min);
  cursor: pointer;
  text-decoration: underline;
}
.tilt-warning__why p {
  margin: 0 0 var(--space-xs);
}
@media (max-width: 480px) {
  .tilt-warning {
    flex-direction: column;
    gap: var(--space-sm);
  }
}
</style>
