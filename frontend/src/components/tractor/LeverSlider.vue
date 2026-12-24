<template>
  <div class="lever" :class="{ 'is-disabled': disabled }" :data-testid="`${testid}-field`">
    <div class="lever-head">
      <label :for="inputId" class="lever-label">{{ label }}</label>
      <span class="lever-readout tabular" :data-testid="`${testid}-readout`">{{ readout }}</span>
    </div>
    <div class="lever-track" :class="{ 'has-detent': kind === 'lever' }">
      <input
        :id="inputId"
        ref="input"
        class="lever-input"
        type="range"
        :min="kind === 'lever' ? -1 : 0"
        max="1"
        step="0.05"
        :value="modelValue"
        :disabled="disabled"
        :aria-valuetext="valueText"
        :aria-describedby="describedBy"
        :aria-keyshortcuts="kind === 'lever' ? 'Escape' : undefined"
        :data-testid="testid"
        @input="onInput"
        @pointerdown="onPointerDown"
        @blur="endGesture('blur')"
        @lostpointercapture="endGesture('cancel')"
        @keydown="onKeyDown"
        @keyup="onKeyUp"
        @keydown.esc.prevent="onEscape"
      >
    </div>
    <div class="lever-ends" aria-hidden="true">
      <template v-if="kind === 'lever'"><span>Reverse</span><span>Neutral</span><span>Forward</span></template>
      <template v-else><span>Idle</span><span>Full</span></template>
    </div>
    <p v-if="confirmedText" class="lever-confirmed tabular" :data-testid="`${testid}-confirmed`">
      {{ confirmedText }}
    </p>
    <p
      v-if="disabled && disabledReason"
      :id="`${inputId}-why`"
      class="lever-why"
      :data-testid="`${testid}-disabled-reason`"
    >
      {{ disabledReason }}
    </p>
    <p
      v-if="refusal"
      :id="`${inputId}-refusal`"
      class="lever-refusal"
      role="alert"
      :data-testid="`${testid}-refusal`"
    >
      {{ refusal }}
    </p>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'

const props = withDefaults(
  defineProps<{
    label: string
    /** The value the operator has commanded (what the slider shows). */
    modelValue: number
    /** What the mower last reported, to show when it differs. null: not known. */
    confirmed: number | null
    kind?: 'lever' | 'throttle'
    disabled?: boolean
    disabledReason?: string | null
    /** The backend's reason for refusing the last command to this control. */
    refusal?: string | null
    testid: string
  }>(),
  { kind: 'lever', disabled: false, disabledReason: null, refusal: null }
)

const emit = defineEmits<{
  'update:modelValue': [value: number]
  /**
   * The gesture ended: pointer up/cancel, the last movement key came up, focus left, or capture
   * was lost. Once per gesture.
   */
  release: [value: number]
  /** Escape: this lever to neutral now. */
  neutral: []
}>()

const input = ref<HTMLInputElement | null>(null)
const inputId = `ctl-${props.testid}`
let gestureActive = false
let pointerId: number | null = null
/** The keys that move a range input. Letting go of one that moved it is letting go (SF-08). */
const MOVE_KEYS = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'PageUp', 'PageDown', 'Home', 'End'])
const keysDown = new Set<string>()
let movedByKey = false

const describedBy = computed(() =>
  [
    props.disabled && props.disabledReason ? `${inputId}-why` : null,
    props.refusal ? `${inputId}-refusal` : null,
  ]
    .filter(Boolean)
    .join(' ') || undefined
)

function leverWord(v: number): string {
  if (v > 0.05) return 'forward'
  if (v < -0.05) return 'reverse'
  return 'neutral'
}

const readout = computed(() => {
  const v = props.modelValue
  if (props.kind === 'throttle') return `${Math.round(v * 100)} %`
  return v > 0.05 || v < -0.05 ? `${leverWord(v)} ${Math.abs(v).toFixed(2)}` : 'neutral'
})

const valueText = computed(() => {
  const v = props.modelValue
  if (props.kind === 'throttle') return v === 0 ? 'idle' : `${Math.round(v * 100)} percent`
  return leverWord(v) === 'neutral' ? 'neutral' : `${leverWord(v)} ${Math.abs(v).toFixed(2)}`
})

const confirmedText = computed(() => {
  if (props.confirmed === null) return 'Mower has not reported a value yet.'
  if (Math.abs(props.confirmed - props.modelValue) < 0.025) return ''
  const c = props.confirmed
  return props.kind === 'throttle'
    ? `Mower reports ${Math.round(c * 100)} %.`
    : `Mower reports ${leverWord(c) === 'neutral' ? 'neutral' : `${leverWord(c)} ${Math.abs(c).toFixed(2)}`}.`
})

function onInput(event: Event) {
  const v = Number((event.target as HTMLInputElement).value)
  gestureActive = true
  if (keysDown.size > 0) movedByKey = true
  emit('update:modelValue', v)
}

function onKeyDown(event: KeyboardEvent) {
  if (MOVE_KEYS.has(event.key)) keysDown.add(event.key)
}

function onKeyUp(event: KeyboardEvent) {
  if (!keysDown.delete(event.key) || keysDown.size > 0) return
  // A pointer still down is still holding the lever: its own release ends the gesture.
  if (movedByKey && pointerId === null) endGesture('release')
}

function onPointerDown(event: PointerEvent) {
  if (pointerId !== null) return // a second finger never takes over a drag
  pointerId = event.pointerId
  gestureActive = true
  window.addEventListener('pointerup', onWindowUp)
  window.addEventListener('pointercancel', onWindowUp)
  window.addEventListener('blur', onWindowBlur)
}

function onWindowUp(event: PointerEvent) {
  if (event.pointerId !== pointerId) return
  endGesture('release')
}
const onWindowBlur = () => endGesture('blur')

function cleanup() {
  pointerId = null
  keysDown.clear()
  movedByKey = false
  window.removeEventListener('pointerup', onWindowUp)
  window.removeEventListener('pointercancel', onWindowUp)
  window.removeEventListener('blur', onWindowBlur)
}

function endGesture(_cause: 'release' | 'cancel' | 'blur') {
  cleanup()
  if (!gestureActive) return
  gestureActive = false
  emit('release', Number(input.value?.value ?? props.modelValue))
}

function onEscape() {
  gestureActive = false
  emit('neutral')
}

onBeforeUnmount(() => {
  const wasActive = gestureActive
  cleanup()
  gestureActive = false
  if (wasActive) emit('release', props.modelValue)
})
</script>

<style scoped>
.lever { display: flex; flex-direction: column; gap: var(--space-xs); padding: var(--space-sm) 0; }
.lever-head { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-sm); flex-wrap: wrap; }
.lever-label { font-weight: 600; color: var(--text); }
.lever-readout { font-weight: 700; color: var(--accent-green); }
.tabular { font-variant-numeric: tabular-nums; }
.lever-track { position: relative; }
/* The neutral detent: a fixed mark at the middle of the travel. */
.lever-track.has-detent::after {
  content: '';
  position: absolute;
  left: 50%;
  top: 50%;
  width: 2px;
  height: 18px;
  margin-left: -1px;
  transform: translateY(-50%);
  background: var(--text-muted);
  pointer-events: none;
}
.lever-input {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: var(--touch-min);
  background: transparent;
  touch-action: pan-y; /* a horizontal drag moves the lever, a vertical one scrolls the page */
  cursor: pointer;
}
.lever-input:focus-visible { outline: var(--focus-ring-width) solid var(--focus-ring-color); outline-offset: var(--focus-ring-offset); border-radius: var(--radius-sm); }
/* One rule per engine: a selector list with an unknown pseudo-element is dropped whole. */
.lever-input::-webkit-slider-runnable-track { height: 6px; background: var(--border-strong); border-radius: 3px; }
.lever-input::-moz-range-track { height: 6px; background: var(--border-strong); border-radius: 3px; }
.lever-input::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: var(--accent-green);
  border: 2px solid var(--text-on-accent);
  margin-top: -13px;
}
.lever-input::-moz-range-thumb {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: var(--accent-green);
  border: 2px solid var(--text-on-accent);
}
.lever-input:disabled { cursor: not-allowed; }
.lever-input:disabled::-webkit-slider-thumb { background: var(--status-unknown); }
.lever-input:disabled::-moz-range-thumb { background: var(--status-unknown); }
.is-disabled .lever-readout { color: var(--text-muted); }
.lever-ends { display: flex; justify-content: space-between; font-size: var(--text-small); color: var(--text-muted); }
.lever-confirmed { font-size: var(--text-small); color: var(--text-muted); margin: 0; }
.lever-why { font-size: var(--text-small); color: var(--text-muted); margin: 0; }
.lever-refusal {
  margin: 0;
  padding: var(--space-sm);
  border: 1px solid var(--danger);
  border-radius: var(--radius-sm);
  background: rgb(var(--danger-rgb) / 0.12);
  color: var(--text);
  font-size: var(--text-label);
}
</style>
