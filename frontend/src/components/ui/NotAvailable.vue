<template>
  <div
    class="t-alert na"
    :class="{ 'na--compact': compact }"
    :data-tone="kind === 'simulated' ? 'sim' : 'unknown'"
    :data-kind="kind"
    role="note"
  >
    <p class="na__head">
      <span class="na__tag">{{ KIND_TEXT[kind] }}</span>
      <strong v-if="what" class="na__what">{{ what }}</strong>
    </p>
    <!-- The reason is the backend's own sentence when it sent one: shown as sent, never summarised. -->
    <p v-if="reason" class="na__reason">{{ reason }}</p>
    <p v-if="action" class="na__action"><span class="na__label">What to do</span> {{ action }}</p>
    <slot />
  </div>
</template>

<script setup lang="ts">
// The one treatment for everything the system cannot read, cannot do or is only
// pretending to: not available, not wired, not configured, not fitted, simulated.
// Words carry the meaning (dashed outline, or the hatched fill for simulated, is
// only the second signal). Each use says what is missing, why, and what the owner
// has to do about it; a state with no known fix omits `action` and says so in `reason`.
export type NotAvailableKind =
  | 'not-available'
  | 'not-wired'
  | 'not-configured'
  | 'not-fitted'
  | 'simulated'

withDefaults(
  defineProps<{
    kind: NotAvailableKind
    /** What is missing, as a noun phrase: "Engine-run sensor". */
    what?: string
    /** Why, in the backend's words where it sent any. */
    reason?: string | null
    /** What the owner must do. */
    action?: string | null
    /** One tight block for a row inside a card. */
    compact?: boolean
  }>(),
  { what: undefined, reason: null, action: null, compact: false }
)

const KIND_TEXT: Record<NotAvailableKind, string> = {
  'not-available': 'Not available',
  'not-wired': 'Not wired',
  'not-configured': 'Not configured',
  'not-fitted': 'Not fitted',
  simulated: 'Simulated',
}
</script>

<style scoped>
.na {
  display: grid;
  gap: var(--space-xs);
  min-width: 0;
  font-family: var(--font-sans);
  font-size: var(--text-body);
  line-height: 1.4;
  text-align: start;
  text-transform: none;
  letter-spacing: normal;
}
.na + .na {
  margin-top: var(--space-sm);
}
.na--compact {
  padding: var(--space-xs) var(--space-sm);
  font-size: var(--text-label);
}
.na p {
  margin: 0;
}
.na__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: var(--space-xs) var(--space-sm);
}
.na__tag {
  flex: none;
  padding: 0 var(--space-sm);
  border: 1px dashed var(--tone);
  border-radius: var(--radius-sm);
  color: var(--tone);
  font-family: var(--font-mono);
  font-size: var(--text-small);
  font-weight: 700;
  letter-spacing: var(--tracking-label);
  text-transform: uppercase;
}
.na[data-kind='simulated'] .na__tag {
  border-style: solid;
  color: var(--text-on-accent);
  background: var(--status-sim);
}
.na__what {
  min-width: 0;
  overflow-wrap: anywhere;
}
.na__reason {
  overflow-wrap: anywhere;
}
.na__label {
  margin-inline-end: var(--space-xs);
  color: var(--text-muted);
  font-weight: 700;
}
</style>
