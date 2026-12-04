<template>
  <div v-if="hasAny" class="trust" data-testid="position-trust">
    <!-- Position: how fresh the fix is. A stale fix is a missing position. -->
    <NotAvailable
      v-if="fix.kind"
      compact
      :kind="fix.kind"
      what="GPS position"
      :reason="fix.reason"
      :action="fix.action"
      data-testid="position-fix"
    />
    <p v-else-if="fix.text" class="trust__line" data-testid="position-fix">
      <span class="trust__label">Fix</span> {{ fix.text }}
    </p>

    <!-- Heading: the estimator's value and source, or its own reason for having none. -->
    <p v-if="heading.text" class="trust__line" data-testid="position-heading">
      <span class="trust__label">Heading</span> {{ heading.text }}
    </p>
    <NotAvailable
      v-else-if="heading.missing"
      compact
      kind="not-available"
      what="Heading"
      :reason="heading.reason"
      :action="heading.action"
      data-testid="position-heading"
    />
    <p class="sr-only" role="status" aria-live="polite">{{ announce }}</p>
  </div>
</template>

<script setup lang="ts">
// How far the position and heading can be trusted, from the fields every position block
// carries (plan 06 section 13): fix_state / age_s / stale and heading / heading_source /
// heading_reason. Fields an older backend does not send are simply not drawn.
import { computed } from 'vue'
import NotAvailable, { type NotAvailableKind } from './NotAvailable.vue'

const props = defineProps<{ position: Record<string, unknown> | null | undefined }>()

const p = computed<Record<string, unknown>>(() => props.position ?? {})
const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const has = (key: string) => key in p.value

const SOURCE: Record<string, string> = {
  gps_course: 'GPS course',
  imu_fused: 'GPS course held by the IMU',
  imu_absolute: 'IMU absolute heading',
}

const fix = computed<{ kind?: NotAvailableKind; text?: string; reason?: string; action?: string }>(() => {
  if (!has('fix_state') && !has('stale')) return {}
  const state = String(p.value.fix_state ?? (p.value.stale ? 'stale' : ''))
  const age = num(p.value.age_s)
  const old = age === null ? 'of unknown age' : `${age.toFixed(1)} s old`
  if (state === 'stale' || p.value.stale === true) {
    return {
      kind: 'not-available',
      reason: `The last fix is ${old}: it is stale, and a stale position counts as no position.`,
      action: 'Check the sky view of the antenna and the RTK corrections. A mission holds neutral and pauses until the fix returns.',
    }
  }
  if (state === 'unavailable') {
    return {
      kind: 'not-available',
      reason: 'The GPS receiver gives no fix.',
      action: 'Check that the receiver is connected and has a view of the sky.',
    }
  }
  if (state === 'simulated') {
    return { kind: 'simulated', reason: 'This position comes from the simulator, not from the receiver.' }
  }
  if (state === 'fresh') return { text: `fresh, ${old}` }
  return state ? { text: `${state} (a state this page does not know), ${old}` } : {}
})

const heading = computed<{ text?: string; missing?: boolean; reason?: string; action?: string | null }>(() => {
  if (!has('heading') && !has('heading_source') && !has('heading_reason')) return {}
  const value = num(p.value.heading)
  const source = typeof p.value.heading_source === 'string' ? p.value.heading_source : null
  if (value !== null && source !== 'none') {
    const sigma = num(p.value.heading_uncertainty_deg)
    const from = source ? (SOURCE[source] ?? `${source.replace(/_/g, ' ')} (unverified source)`) : 'unstated source'
    return { text: `${value.toFixed(0)}° from ${from}${sigma === null ? '' : `, ±${sigma.toFixed(0)}°`}` }
  }
  const reason = typeof p.value.heading_reason === 'string' && p.value.heading_reason ? p.value.heading_reason : null
  return {
    missing: true,
    reason: reason ?? 'The mower reports no heading and gives no reason.',
    // The backend's sentence already says what to do; only add it when there is none.
    action: reason ? null : 'Drive the mower forward a few metres in a straight line by hand to establish the heading.',
  }
})

const hasAny = computed(() => Boolean(fix.value.kind || fix.value.text || heading.value.text || heading.value.missing))
// Only what changes the operator's next move is announced, not every reading.
const announce = computed(() => {
  const parts: string[] = []
  if (fix.value.kind === 'not-available') parts.push('GPS position not available.')
  if (heading.value.missing) parts.push(`Heading not available. ${heading.value.reason ?? ''}`)
  return parts.join(' ')
})
</script>

<style scoped>
.trust {
  display: grid;
  gap: var(--space-sm);
  min-width: 0;
}
.trust__line {
  margin: 0;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.trust__label {
  margin-inline-end: var(--space-xs);
  color: var(--text-muted);
  font-weight: 700;
}
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
</style>
