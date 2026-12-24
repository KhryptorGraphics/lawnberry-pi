<template>
  <div class="card" data-testid="camera-picture">
    <div class="card-header">
      <h3>Camera picture</h3>
    </div>
    <div class="card-body">
      <p class="form-text text-muted">
        Exposure and tone for the cameras, applied to the running stream (the camera is not
        restarted). The CSI camera takes exposure compensation; the USB stereo pair meters
        automatically and takes the tone controls only.
      </p>

      <p v-if="unavailable" class="field-error" data-testid="camera-picture-unavailable">
        {{ detail }}
      </p>

      <template v-else>
        <div v-for="slider in SLIDERS" :key="slider.key" class="form-group">
          <label :for="`cam-${slider.key}`">
            {{ slider.label }}
            <output :data-testid="`cam-${slider.key}-value`">{{ display(slider.key) }}</output>
          </label>
          <input
            :id="`cam-${slider.key}`"
            v-model.number="values[slider.key]"
            type="range"
            class="form-control"
            :min="slider.min"
            :max="slider.max"
            :step="slider.step"
            :data-testid="`cam-${slider.key}`"
          >
          <small class="form-text text-muted">{{ slider.help }}</small>
        </div>

        <div class="actions">
          <button
            type="button"
            class="btn btn-primary"
            :disabled="busy"
            data-testid="camera-picture-apply"
            @click="apply"
          >
            {{ busy ? 'Applying…' : 'Apply' }}
          </button>
          <button
            type="button"
            class="btn btn-secondary"
            :disabled="busy"
            data-testid="camera-picture-reset"
            @click="reset"
          >
            Neutral
          </button>
        </div>

        <p
          v-if="message"
          class="form-text"
          :data-tone="ok ? 'ok' : 'fault'"
          data-testid="camera-picture-message"
        >
          {{ message }}
        </p>
        <ul v-if="refused.length" class="refused" data-testid="camera-picture-refused">
          <li v-for="entry in refused" :key="entry.name">
            <strong>{{ entry.name }}</strong>: {{ entry.why }}
          </li>
        </ul>
      </template>
    </div>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { getCameraPicture, setCameraPicture } from '@/services/api'
import { NEUTRAL_PICTURE, type CameraPictureControls } from '@/types/camera'
import { describeApiFailure, failureText } from '@/utils/apiError'

type SliderKey = keyof CameraPictureControls

const SLIDERS: ReadonlyArray<{
  key: SliderKey
  label: string
  min: number
  max: number
  step: number
  help: string
}> = [
  {
    key: 'exposure_ev',
    label: 'Exposure compensation',
    min: -4,
    max: 4,
    step: 0.1,
    help: 'Stops on top of auto-exposure: +1 is one stop brighter. This is the knob for a dark picture.',
  },
  { key: 'brightness', label: 'PiCam2 brightness', min: -1, max: 1, step: 0.05, help: 'Tone offset on the Pi Camera v2: shifts the whole picture lighter or darker.' },
  { key: 'contrast', label: 'Contrast', min: -1, max: 1, step: 0.05, help: 'Spread between the darkest and lightest tones.' },
  { key: 'saturation', label: 'Saturation', min: -1, max: 1, step: 0.05, help: 'Colour intensity.' },
  { key: 'sharpness', label: 'Sharpness', min: -1, max: 1, step: 0.05, help: 'Edge emphasis.' },
  {
    key: 'gain',
    label: 'Sensor gain',
    min: -1,
    max: 1,
    step: 0.05,
    help: 'Gain on the USB stereo pair in a dim scene. The CSI camera lets auto-exposure own it and says so.',
  },
  {
    key: 'gamma',
    label: 'Gamma',
    min: -1,
    max: 1,
    step: 0.05,
    help: 'Tone curve for the USB pair: its minimum crushes midtones, so raising this lifts a dim picture.',
  },
  {
    key: 'stereo_brightness',
    label: 'Stereo brightness (USB pair)',
    min: -1,
    max: 1,
    step: 0.05,
    help: 'Both USB eyes, independent of PiCam2: its own device, its own brightness.',
  },
]

const values = ref<Record<SliderKey, number>>({ ...NEUTRAL_PICTURE })
// What the camera last acknowledged; a slider is "dirty" only when it differs from this, so an
// Apply sends the operator's change alone instead of rewriting every control.
const saved = ref<Record<SliderKey, number>>({ ...NEUTRAL_PICTURE })
const busy = ref(false)
const unavailable = ref(false)
const detail = ref<string | null>(null)
const message = ref<string | null>(null)
const ok = ref(true)
const refused = ref<Array<{ name: string; why: string }>>([])

function display(key: SliderKey): string {
  const value = values.value[key]
  return key === 'exposure_ev' ? `${value > 0 ? '+' : ''}${value.toFixed(1)} EV` : value.toFixed(2)
}

function adopt(controls: Partial<CameraPictureControls> | undefined): void {
  if (!controls) return
  for (const slider of SLIDERS) {
    const value = controls[slider.key]
    if (typeof value === 'number') {
      values.value[slider.key] = value
      saved.value[slider.key] = value
    }
  }
}

/** Only the sliders that differ from what the camera acknowledged. */
function dirtyPatch(): Partial<CameraPictureControls> {
  const patch: Partial<CameraPictureControls> = {}
  for (const slider of SLIDERS) {
    if (values.value[slider.key] !== saved.value[slider.key]) {
      patch[slider.key] = values.value[slider.key]
    }
  }
  return patch
}

async function load(): Promise<void> {
  try {
    const reply = await getCameraPicture()
    unavailable.value = !reply.available
    detail.value = reply.available
      ? null
      : (reply.detail ?? 'The camera service is not running, so there is nothing to adjust.')
    adopt(reply.controls)
    if (reply.available) collect(reply.picture_controls.refused)
  } catch (e) {
    unavailable.value = true
    detail.value = failureText(describeApiFailure(e), 'Could not read the camera settings')
  }
}

function collect(refusals: Record<string, string> | undefined): void {
  refused.value = Object.entries(refusals ?? {}).map(([name, why]) => ({ name, why }))
}

async function send(patch: Partial<CameraPictureControls>): Promise<void> {
  busy.value = true
  message.value = null
  try {
    const reply = await setCameraPicture(patch)
    ok.value = reply.status === 'success'
    // The camera's report is authoritative: a value it clamped or refused replaces the slider.
    adopt(reply.controls)
    collect(reply.picture_controls.refused)
    message.value = ok.value
      ? 'Applied to the running camera.'
      : (reply.detail ?? 'The camera refused the change.')
  } catch (e) {
    ok.value = false
    message.value = failureText(describeApiFailure(e), 'Apply')
  } finally {
    busy.value = false
  }
}

async function apply(): Promise<void> {
  const patch = dirtyPatch()
  if (Object.keys(patch).length === 0) {
    ok.value = true
    message.value = 'No change to apply.'
    return
  }
  await send(patch)
}

async function reset(): Promise<void> {
  // Neutral is the explicit reset of every control this card shows, so all of them are sent.
  values.value = { ...NEUTRAL_PICTURE }
  await send({ ...NEUTRAL_PICTURE })
}

onMounted(load)
</script>

<style scoped>
.actions {
  display: flex;
  gap: 0.5rem;
  margin: 0.75rem 0;
}
.form-group output {
  margin-left: 0.5rem;
  font-variant-numeric: tabular-nums;
  opacity: 0.85;
}
.refused {
  margin: 0.25rem 0 0;
  padding-left: 1.25rem;
}
</style>
