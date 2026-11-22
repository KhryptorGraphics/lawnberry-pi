<template>
  <span class="applies" :data-applies="kind" data-testid="applies">
    <span :id="id" class="applies__tag">{{ label }}</span>
    <details v-if="field?.applies_detail" class="applies__why">
      <summary>Why</summary>
      <span class="applies__detail">{{ field.applies_detail }}</span>
    </details>
  </span>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { APPLIES_TEXT, type Applies, type SchemaField, type SchemaState } from './settingsSchema'

// When a change takes effect, in the backend's own terms (GET /settings/schema), never guessed.
const props = defineProps<{
  /** The schema row for this key; null when the schema does not list it. */
  field: SchemaField | null
  schemaState: SchemaState
  /** Referenced by the field's aria-describedby. */
  id: string
}>()

const kind = computed(() => (props.field ? props.field.applies : 'unknown'))

const label = computed(() => {
  if (props.field) {
    return APPLIES_TEXT[props.field.applies as Applies] ?? `Applies: ${props.field.applies}`
  }
  if (props.schemaState === 'loading') return 'Reading when this applies…'
  if (props.schemaState === 'failed') return 'When this applies is not known: the settings schema could not be read.'
  return 'When this applies is not known: the backend schema does not list this field.'
})
</script>

<style scoped>
.applies {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: var(--space-xs) var(--space-sm);
  margin-top: var(--space-xs);
  font-size: var(--text-small);
  color: var(--text-muted);
  min-width: 0;
}
.applies__tag {
  padding: 0 var(--space-xs);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  overflow-wrap: anywhere;
}
.applies[data-applies='immediately'] .applies__tag,
.applies[data-applies='on_restart'] .applies__tag {
  color: var(--text);
}
/* Saved but not acted on, or not known: dashed, like every "unknown" in this app. */
.applies[data-applies='stored_only'] .applies__tag,
.applies[data-applies='unknown'] .applies__tag {
  border-style: dashed;
}
.applies__why summary {
  cursor: pointer;
  color: var(--text-muted);
  text-decoration: underline;
  text-underline-offset: 2px;
}
.applies__detail {
  display: block;
  margin-top: var(--space-xs);
  overflow-wrap: anywhere;
}
</style>
