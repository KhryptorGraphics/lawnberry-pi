<template>
  <section v-if="secrets.length" class="secrets" :aria-labelledby="`${group}-secrets-title`" :data-testid="`secrets-${group}`">
    <h4 :id="`${group}-secrets-title`" class="secrets__title">Stored secrets</h4>
    <p class="secrets__note">
      The mower never sends a stored secret back, only whether one is stored and its last four characters.
      Saving the other fields keeps it as it is.
    </p>
    <ul class="secrets__list">
      <li v-for="s in secrets" :key="id(s)" class="secret" :data-testid="`secret-${id(s)}`">
        <div class="secret__head">
          <span class="secret__name">{{ label(s) }}</span>
          <span class="secret__state" :data-state="stateOf(s)" :data-testid="`secret-${id(s)}-state`">{{ stateText(s) }}</span>
        </div>
        <p v-if="unused(s)" class="secret__why">{{ unused(s) }}</p>

        <div v-if="editing === id(s)" class="secret__edit">
          <label :for="`secret-input-${group}-${id(s)}`">New value for {{ label(s) }}</label>
          <input
            :id="`secret-input-${group}-${id(s)}`"
            v-model="draft"
            type="password"
            class="form-control"
            autocomplete="new-password"
            autocapitalize="off"
            spellcheck="false"
            :data-testid="`secret-${id(s)}-input`"
            @keydown.enter.prevent="keep(s)"
            @keydown.esc.prevent="cancel"
          >
          <div class="secret__actions">
            <button type="button" class="btn btn-primary" :disabled="!draft.trim()" :data-testid="`secret-${id(s)}-use`" @click="keep(s)">
              Use this value
            </button>
            <button type="button" class="btn btn-secondary" @click="cancel">Cancel</button>
          </div>
          <p class="secret__why">It is sent when you press Save below, and is not shown again.</p>
        </div>
        <div v-else class="secret__actions">
          <button
            v-if="!unused(s)"
            type="button"
            class="btn btn-secondary"
            :aria-label="`${s.configured ? 'Replace' : 'Set'} ${label(s)}`"
            :data-testid="`secret-${id(s)}-replace`"
            @click="begin(s)"
          >
            {{ s.configured ? 'Replace' : 'Set' }}
          </button>
          <button
            v-if="s.configured && !isClear(s)"
            type="button"
            class="btn btn-secondary"
            :aria-label="`Remove ${label(s)}`"
            :data-testid="`secret-${id(s)}-remove`"
            @click="remove(s)"
          >
            Remove
          </button>
          <button
            v-if="modelValue[id(s)] !== undefined"
            type="button"
            class="btn btn-secondary"
            :aria-label="`Undo the change to ${label(s)}`"
            :data-testid="`secret-${id(s)}-undo`"
            @click="undo(s)"
          >
            Undo
          </button>
        </div>
      </li>
    </ul>
    <p class="sr-only" role="status" aria-live="polite">{{ announce }}</p>
  </section>
</template>

<script setup lang="ts">
// One row per secret the backend holds for a settings group: "configured ••••abcd" with a
// Replace action, never the secret itself. A row that is not touched is not sent, and the
// backend keeps what it has (see utils/secrets.ts).
import { ref } from 'vue'
import { secretId, type SecretWrite, type StoredSecret } from '@/utils/secrets'

const props = withDefaults(
  defineProps<{
    group: string
    secrets: StoredSecret[]
    /** Pending writes by dotted key; sent with the group's next save. */
    modelValue: Record<string, SecretWrite>
    /** Keys nothing in the backend reads, with the sentence that says so: no Replace is offered. */
    unusedKeys?: Record<string, string>
  }>(),
  { unusedKeys: () => ({}) }
)
const emit = defineEmits<{ 'update:modelValue': [value: Record<string, SecretWrite>] }>()

const editing = ref<string | null>(null)
const draft = ref('')
const announce = ref('')

const id = (s: StoredSecret) => secretId(s.path)
const label = (s: StoredSecret) => s.path.join(' › ').replace(/_/g, ' ')
const unused = (s: StoredSecret) => props.unusedKeys[id(s)] ?? null
const isClear = (s: StoredSecret) => typeof props.modelValue[id(s)] === 'object'

function stateOf(s: StoredSecret) {
  const w = props.modelValue[id(s)]
  if (typeof w === 'string') return 'pending'
  if (w) return 'pending'
  return s.configured ? 'configured' : 'empty'
}
function stateText(s: StoredSecret) {
  const w = props.modelValue[id(s)]
  if (typeof w === 'string') return 'New value entered, not saved yet'
  if (w) return 'Will be removed when you save'
  if (!s.configured) return 'Not configured'
  return s.last4 ? `Configured ••••${s.last4}` : 'Configured (too short to show an ending)'
}

function set(key: string, value: SecretWrite | undefined) {
  const next = { ...props.modelValue }
  if (value === undefined) delete next[key]
  else next[key] = value
  emit('update:modelValue', next)
}
function begin(s: StoredSecret) {
  editing.value = id(s)
  draft.value = ''
}
function cancel() {
  editing.value = null
  draft.value = ''
}
function keep(s: StoredSecret) {
  if (!draft.value.trim()) return
  set(id(s), draft.value)
  announce.value = `New ${label(s)} entered. Press Save to store it.`
  cancel()
}
function remove(s: StoredSecret) {
  set(id(s), { clear: true })
  announce.value = `${label(s)} will be removed when you save.`
}
function undo(s: StoredSecret) {
  set(id(s), undefined)
  announce.value = `Change to ${label(s)} undone.`
}
</script>

<style scoped>
.secrets {
  margin: 0 0 var(--space-md);
  padding: var(--space-md);
  border: 1px solid var(--primary-light);
  border-radius: var(--radius-md);
}
.secrets__title {
  margin: 0 0 var(--space-xs);
  font-size: var(--text-body);
}
.secrets__note,
.secret__why {
  margin: 0 0 var(--space-sm);
  color: var(--text-muted);
  font-size: var(--text-label);
  overflow-wrap: anywhere;
}
.secrets__list {
  display: grid;
  gap: var(--space-md);
  margin: 0;
  padding: 0;
  list-style: none;
}
.secret__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: var(--space-xs) var(--space-md);
  margin-bottom: var(--space-xs);
}
.secret__name {
  font-weight: 700;
  overflow-wrap: anywhere;
}
.secret__state {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  color: var(--accent-green);
}
.secret__state[data-state='empty'] {
  color: var(--text-muted);
}
.secret__state[data-state='pending'] {
  color: var(--warning);
}
.secret__edit {
  display: grid;
  gap: var(--space-xs);
}
.secret__actions {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-sm);
}
.secret__actions .btn {
  min-height: var(--touch-min);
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
