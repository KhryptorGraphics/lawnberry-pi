<template>
  <div class="attest" data-testid="attestation">
    <div class="attest-row">
      <span class="attest-label">Operator attestation</span>
      <span class="badge" :class="status.cls" data-testid="attestation-state">{{ status.badge }}</span>
    </div>
    <p class="hint" data-testid="attestation-status">{{ status.text }}</p>
    <button
      type="button"
      class="btn btn-secondary"
      :disabled="lock !== null || loading"
      :aria-describedby="lock ? 'attest-why' : undefined"
      data-testid="attest-open"
      @click="openDialog"
    >
      {{ loading ? 'Loading the sentence…' : 'Attest area clear…' }}
    </button>
    <p v-if="lock" id="attest-why" class="hint" data-testid="attest-lock">{{ lock }}</p>
    <p v-if="notice" class="refusal" role="alert" data-testid="attest-refusal">{{ notice }}</p>

    <div v-if="info" class="attest-overlay" @click.self="close">
      <div
        ref="dialogRef"
        class="attest-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="attest-title"
        aria-describedby="attest-sentence"
        data-testid="attest-dialog"
      >
        <h3 id="attest-title">Attest the area clear</h3>
        <p class="hint">
          Check every word is true before you confirm. One attestation is good for one blade engagement or
          one autonomous start within {{ info.valid_for_s }} s, and is void after an E-stop or a revoke.
        </p>
        <blockquote id="attest-sentence" class="sentence" data-testid="attest-sentence">{{ info.sentence }}</blockquote>
        <label class="field">
          <span>Type the clear distance in the sentence ({{ distanceText }} m)</span>
          <input
            v-model="typed"
            type="number"
            inputmode="decimal"
            min="0"
            step="any"
            autocomplete="off"
            data-testid="attest-distance"
          >
        </label>
        <p v-if="dialogError" class="refusal" role="alert" data-testid="attest-dialog-refusal">{{ dialogError }}</p>
        <div class="actions">
          <button type="button" class="btn" data-testid="attest-cancel" @click="close">Cancel</button>
          <button
            type="button"
            class="btn btn-danger"
            :disabled="!typedMatches || sending"
            data-testid="attest-confirm"
            @click="confirm"
          >
            I attest this
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
// Owner ruling R17 (decision brief D-05): blade-on and every autonomous start need the operator's
// attestation that the area is clear. The sentence and its clear distance N are the backend's
// (GET /api/v2/tractor/attest); this control never carries a copy of the wording. The backend
// checks the sentence and the typed distance again and refuses with a reason.
import { computed, ref } from 'vue'
import { getAttestation, postAttestation } from '@/services/api'
import { useFocusTrap } from '@/composables/useFocusTrap'
import { failureMessage } from '@/utils/apiError'
import type { AttestationInfo, TractorState } from '@/types/control'

const props = defineProps<{ state: TractorState | null }>()
const emit = defineEmits<{ (e: 'attested'): void }>()

/** What may hold an attestation (TractorState.attestation_in_use_by), in words. */
const USE_WORDS: Record<string, string> = {
  blade: 'the blade engagement',
  mission: 'a mission',
  ai: 'the AI drive loop',
  caller_leg: 'a plan run',
}

const info = ref<AttestationInfo | null>(null)
const typed = ref<string | number>('')
const loading = ref(false)
const sending = ref(false)
const notice = ref<string | null>(null)
const dialogError = ref<string | null>(null)
const dialogRef = ref<HTMLElement | null>(null)
const open = computed(() => info.value !== null)
useFocusTrap(dialogRef, open, () => close())

/** 5 reads "5", 2.5 reads "2.5", as the backend prints N in the sentence. */
const metres = (v: number) => `${Number(v.toFixed(2))}`
const distanceText = computed(() =>
  info.value?.required_distance_m == null ? '?' : metres(info.value.required_distance_m)
)
const typedMatches = computed(() => {
  const required = info.value?.required_distance_m
  const text = String(typed.value).trim()
  return required != null && text !== '' && Math.abs(Number(text) - required) < 1e-6
})

const status = computed<{ badge: string; cls: string; text: string }>(() => {
  const s = props.state
  if (!s) return { badge: 'UNKNOWN', cls: 'badge-off', text: 'No state from the mower yet.' }
  if (s.attested) {
    const d = s.attestation_distance_m == null ? '' : ` for ${metres(s.attestation_distance_m)} m`
    if (s.attestation_in_use_by) {
      const by = USE_WORDS[s.attestation_in_use_by] ?? s.attestation_in_use_by
      return { badge: 'IN USE', cls: 'badge-on', text: `Attested clear${d}, in use by ${by}.` }
    }
    const left = s.attestation_expires_in_s == null ? '' : ` ${Math.ceil(s.attestation_expires_in_s)} s left`
    return {
      badge: 'ATTESTED',
      cls: 'badge-on',
      text: `Attested clear${d}:${left} to engage the blade or start one autonomous run.`,
    }
  }
  return {
    badge: 'NOT ATTESTED',
    cls: 'badge-warn',
    text:
      'Engaging the blade and every autonomous start (a mission, the AI loop, a plan) need your attestation that the area is clear. It is void after an E-stop, a revoke or 60 s unused.',
  }
})

const lock = computed<string | null>(() => {
  const s = props.state
  if (!s) return 'No state from the mower yet.'
  if (s.enabled === false) return 'Disabled in config.'
  if (s.emergency_stop_active) return 'E-stop latched: clear it first, then attest.'
  return null
})

async function openDialog() {
  notice.value = null
  dialogError.value = null
  typed.value = ''
  loading.value = true
  try {
    const served = await getAttestation()
    if (served.cannot_attest || !served.sentence) {
      notice.value = served.cannot_attest ?? 'The mower served no sentence to confirm.'
      return
    }
    info.value = served
  } catch (error) {
    notice.value = failureMessage(error, 'Attestation')
  } finally {
    loading.value = false
  }
}

function close() {
  info.value = null
  typed.value = ''
  dialogError.value = null
}

async function confirm() {
  const served = info.value
  if (!served?.sentence || !typedMatches.value) return
  sending.value = true
  dialogError.value = null
  try {
    await postAttestation(served.sentence, Number(String(typed.value).trim()))
    close()
    emit('attested')
  } catch (error) {
    dialogError.value = failureMessage(error, 'Attestation refused')
  } finally {
    sending.value = false
  }
}
</script>

<style scoped>
.attest { margin-top: var(--space-md); padding-top: var(--space-md); border-top: 1px solid var(--border-strong); }
.attest-row { display: flex; justify-content: space-between; align-items: center; gap: var(--space-sm); margin-bottom: var(--space-sm); }
.attest-label { font-weight: 600; }
.attest .btn { width: 100%; }
.hint { color: var(--text-muted); font-size: var(--text-label); margin: var(--space-sm) 0; }
.refusal { margin: var(--space-sm) 0; padding: var(--space-sm) var(--space-md); border: 1px solid var(--danger); border-radius: var(--radius-sm); background: rgb(var(--danger-rgb) / 0.12); font-size: var(--text-label); overflow-wrap: anywhere; }
.badge { padding: 0.25rem 0.6rem; border-radius: var(--radius-sm); font-size: 0.75rem; font-weight: 700; white-space: nowrap; }
.badge-on { background: rgb(var(--mint-rgb) / 0.2); color: var(--accent-green); border: 1px solid var(--accent-green); }
.badge-off { background: var(--surface-2); color: var(--text-muted); border: 1px solid var(--border-strong); }
.badge-warn { background: rgb(var(--amber-rgb) / 0.2); color: var(--warning); border: 1px dashed var(--warning); }
.attest-overlay {
  position: fixed;
  /* Stop above the E-stop dock so the dialog's buttons are never behind it. */
  inset: 0 0 var(--dock-height) 0;
  background: rgba(0, 0, 0, 0.55);
  z-index: calc(var(--z-modal) + 100);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1rem;
}
.attest-dialog {
  width: min(480px, 100%);
  max-height: 100%;
  overflow-y: auto;
  background: var(--surface-1);
  color: var(--text);
  border-radius: var(--radius-md);
  border: 1px solid var(--border-strong);
  padding: var(--space-md);
}
.attest-dialog h3 { margin: 0 0 var(--space-sm); }
.sentence { margin: var(--space-md) 0; padding: var(--space-sm) var(--space-md); border-left: 3px solid var(--warning); font-weight: 600; line-height: 1.45; }
.field { display: flex; flex-direction: column; gap: var(--space-xs); font-size: var(--text-label); }
.field input { min-height: var(--touch-min); font-size: 1rem; padding: 0 var(--space-sm); }
.actions { display: flex; justify-content: flex-end; gap: var(--space-sm); margin-top: var(--space-md); flex-wrap: wrap; }
.actions .btn { width: auto; min-height: var(--touch-min); }
</style>
