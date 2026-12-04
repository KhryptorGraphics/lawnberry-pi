<template>
  <form
    class="schedule-form"
    novalidate
    data-testid="schedule-form"
    @submit.prevent="save"
  >
    <h3 class="t-sub__title">{{ schedule ? `Edit "${schedule.name}"` : 'New schedule' }}</h3>
    <p
      v-if="formError"
      class="t-alert"
      data-tone="fault"
      role="alert"
      data-testid="schedule-form-error"
    >
      {{ formError }}
    </p>

    <div class="field">
      <label :for="id('name')">Name</label>
      <input
        :id="id('name')"
        ref="nameRef"
        v-model="name"
        class="form-control"
        maxlength="80"
        autocomplete="off"
        :aria-invalid="!!errors.name"
        :aria-describedby="errors.name ? id('name-error') : undefined"
      >
      <p
        v-if="errors.name"
        :id="id('name-error')"
        class="field-error"
        data-testid="error-name"
      >
        {{ errors.name }}
      </p>
    </div>

    <fieldset class="field" :aria-describedby="errors.days ? id('days-error') : undefined">
      <legend>Days</legend>
      <div class="choices">
        <label v-for="d in DAY_NAMES" :key="d.id" class="choice">
          <input
            v-model="days"
            type="checkbox"
            :value="d.id"
            :aria-invalid="!!errors.days"
            :aria-describedby="errors.days ? id('days-error') : undefined"
          >
          {{ d.label }}
        </label>
      </div>
      <p
        v-if="errors.days"
        :id="id('days-error')"
        class="field-error"
        data-testid="error-days"
      >
        {{ errors.days }}
      </p>
    </fieldset>

    <div class="pair">
      <div class="field">
        <label :for="id('time')">Time</label>
        <input
          :id="id('time')"
          v-model="time"
          type="time"
          step="60"
          class="form-control"
          :aria-invalid="!!errors.time"
          :aria-describedby="errors.time ? `${id('time-hint')} ${id('time-error')}` : id('time-hint')"
        >
        <p :id="id('time-hint')" class="t-muted t-small t-text">Local time in the timezone you choose. The list shows it as 24-hour HH:MM.</p>
        <p
          v-if="errors.time"
          :id="id('time-error')"
          class="field-error"
          data-testid="error-time"
        >
          {{ errors.time }}
        </p>
      </div>
      <div class="field">
        <label :for="id('timezone')">Timezone</label>
        <select
          :id="id('timezone')"
          v-model="timezone"
          class="form-control"
          :aria-invalid="!!errors.timezone"
          :aria-describedby="errors.timezone ? id('timezone-error') : undefined"
        >
          <option v-for="tz in zoneNames" :key="tz" :value="tz">{{ tz }}</option>
        </select>
        <p
          v-if="errors.timezone"
          :id="id('timezone-error')"
          class="field-error"
          data-testid="error-timezone"
        >
          {{ errors.timezone }}
        </p>
      </div>
    </div>

    <fieldset class="field" :aria-describedby="errors.job ? id('job-error') : undefined">
      <legend>What to mow</legend>
      <div class="choices">
        <label class="choice"><input v-model="kind" type="radio" value="job"> A planning job</label>
        <label class="choice"><input v-model="kind" type="radio" value="zones"> Zones from the map</label>
      </div>
      <template v-if="kind === 'job'">
        <label :for="id('job')" class="visually-hidden">Planning job</label>
        <select
          v-if="jobs.length"
          :id="id('job')"
          v-model="jobId"
          class="form-control"
          :aria-invalid="!!errors.job"
          :aria-describedby="errors.job ? id('job-error') : undefined"
        >
          <option value="">Choose a planning job</option>
          <option v-for="j in jobs" :key="j.id" :value="j.id">{{ j.name || j.id }}</option>
        </select>
        <p v-else class="t-muted t-small t-text">The mower holds no planning jobs. Choose zones instead.</p>
      </template>
      <div v-else-if="zones.length" class="choices">
        <label v-for="z in zones" :key="z.id" class="choice">
          <input
            v-model="zoneIds"
            type="checkbox"
            :value="z.id"
            :aria-invalid="!!errors.job"
            :aria-describedby="errors.job ? id('job-error') : undefined"
          >
          {{ z.name }}
        </label>
      </div>
      <p v-else class="t-muted t-small t-text">No zones are saved on the map. Draw them in Maps first.</p>
      <p
        v-if="errors.job"
        :id="id('job-error')"
        class="field-error"
        data-testid="error-job"
      >
        {{ errors.job }}
      </p>
    </fieldset>

    <fieldset class="field">
      <legend>Skip when</legend>
      <div class="skip">
        <label class="choice">
          <input
            v-model="raining"
            type="checkbox"
            :disabled="!canSkip('raining')"
            :aria-invalid="!!errors.raining"
            :aria-describedby="skipHelp('raining')"
          >
          It is raining
        </label>
        <p
          v-if="!canSkip('raining')"
          :id="id('raining-why')"
          class="t-muted t-small t-text"
          data-testid="skip-raining-why"
        >
          {{ options?.skip_if.raining.reason ?? 'The backend did not say whether it can.' }}
        </p>
        <p v-if="errors.raining" :id="id('raining-error')" class="field-error">{{ errors.raining }}</p>
      </div>
      <div class="skip">
        <label :for="id('wind')">The wind is above (m/s)</label>
        <input
          :id="id('wind')"
          v-model="wind"
          type="number"
          min="0.1"
          max="60"
          step="0.1"
          inputmode="decimal"
          class="form-control wind"
          :disabled="!canSkip('wind_above_ms')"
          :aria-invalid="!!errors.wind"
          :aria-describedby="skipHelp('wind')"
        >
        <p
          v-if="!canSkip('wind_above_ms')"
          :id="id('wind-why')"
          class="t-muted t-small t-text"
          data-testid="skip-wind-why"
        >
          {{ options?.skip_if.wind_above_ms.reason ?? 'The backend did not say whether it can.' }}
        </p>
        <p v-if="errors.wind" :id="id('wind-error')" class="field-error">{{ errors.wind }}</p>
      </div>
    </fieldset>

    <label class="choice">
      <input v-model="enabled" type="checkbox" :aria-invalid="!!errors.enabled"> Enabled: remind me at these times
    </label>
    <p v-if="errors.enabled" class="field-error">{{ errors.enabled }}</p>

    <div class="actions">
      <button
        type="submit"
        class="t-btn"
        :disabled="saving"
        data-testid="schedule-save"
      >
        {{ saving ? 'Saving…' : 'Save schedule' }}
      </button>
      <button
        type="button"
        class="t-btn"
        data-tone="warn"
        :disabled="saving"
        @click="$emit('cancel')"
      >
        Cancel
      </button>
    </div>
  </form>
</template>

<script setup lang="ts">
import { computed, nextTick, reactive, ref } from 'vue'
import { useApiService } from '@/services/api'
import { describeApiFailure, failureText } from '@/utils/apiError'
import type { Schedule, ScheduleOptions } from '@/stores/schedules'

const props = defineProps<{
  /** The schedule being edited; null for a new one. */
  schedule: Schedule | null
  options: ScheduleOptions | null
  defaultTimezone: string
  jobs: Array<{ id: string; name: string }>
  zones: Array<{ id: string; name: string }>
}>()
const emit = defineEmits<{ saved: [schedule: Schedule]; cancel: [] }>()

const DAY_NAMES = [
  { id: 'mon', label: 'Mon' }, { id: 'tue', label: 'Tue' }, { id: 'wed', label: 'Wed' },
  { id: 'thu', label: 'Thu' }, { id: 'fri', label: 'Fri' }, { id: 'sat', label: 'Sat' }, { id: 'sun', label: 'Sun' },
]
// The backend's own sentences (backend/src/models/schedule.py), so a refusal reads the same either way.
const MSG = {
  name: 'Give the schedule a name of 1 to 80 characters.',
  days: 'Pick at least one day.',
  time: 'Use 24-hour HH:MM, for example 07:30.',
  timezone: 'Choose a timezone.',
  job: 'Choose a planning job or at least one zone.',
}

type FieldKey = 'name' | 'days' | 'time' | 'timezone' | 'job' | 'raining' | 'wind' | 'enabled'
const api = useApiService()
const prefix = `sf-${props.schedule?.id ?? 'new'}`
const id = (part: string) => `${prefix}-${part}`

const s = props.schedule
const name = ref(s?.name ?? '')
const days = ref<string[]>(s ? [...s.days] : [])
const time = ref(s?.time ?? '')
const timezone = ref(s?.timezone ?? props.defaultTimezone)
const kind = ref<'job' | 'zones'>(s?.job.planning_job_id ? 'job' : 'zones')
const jobId = ref(s?.job.planning_job_id ?? '')
const zoneIds = ref<string[]>(s ? [...s.job.zones] : [])
const raining = ref(s?.skip_if.raining ?? false)
const wind = ref<string | number>(s?.skip_if.wind_above_ms ?? '')
const enabled = ref(s?.enabled ?? true)
const errors = reactive<Partial<Record<FieldKey, string>>>({})
const formError = ref<string | null>(null)
const saving = ref(false)
const nameRef = ref<HTMLInputElement | null>(null)

// Every IANA zone the browser knows, plus the backend's default and the schedule's own.
const zoneNames = computed(() => {
  const list = (Intl as unknown as { supportedValuesOf?: (key: 'timeZone') => string[] }).supportedValuesOf
  const known = typeof list === 'function' ? list('timeZone') : []
  return [...new Set([...known, props.defaultTimezone, s?.timezone].filter((z): z is string => !!z))].sort()
})

const canSkip = (option: 'raining' | 'wind_above_ms') => props.options?.skip_if[option]?.available === true
const skipHelp = (key: 'raining' | 'wind') => {
  const ids = [canSkip(key === 'wind' ? 'wind_above_ms' : 'raining') ? '' : id(`${key}-why`), errors[key] ? id(`${key}-error`) : '']
  return ids.filter(Boolean).join(' ') || undefined
}

/** A backend field name -> the control it belongs to. */
function fieldOf(field: string): FieldKey | null {
  const head = field.split('.')[0]
  if (field === 'skip_if.raining') return 'raining'
  if (field.startsWith('skip_if')) return 'wind'
  return (['name', 'days', 'time', 'timezone', 'job', 'enabled'] as const).find((k) => k === head) ?? null
}

function clearErrors() {
  for (const k of Object.keys(errors) as FieldKey[]) delete errors[k]
  formError.value = null
}

async function focusFirstError() {
  await nextTick()
  const el = document.querySelector<HTMLElement>(`[data-testid="schedule-form"] [aria-invalid="true"]`)
  el?.focus()
}

function clientCheck(): boolean {
  const n = name.value.trim()
  if (n.length < 1 || n.length > 80) errors.name = MSG.name
  if (!days.value.length) errors.days = MSG.days
  if (!/^([01]\d|2[0-3]):[0-5]\d$/.test(time.value)) errors.time = MSG.time
  if (!timezone.value) errors.timezone = MSG.timezone
  if (kind.value === 'job' ? !jobId.value : !zoneIds.value.length) errors.job = MSG.job
  return Object.keys(errors).length === 0
}

async function save() {
  if (saving.value) return
  clearErrors()
  if (!clientCheck()) return focusFirstError()
  const windText = String(wind.value).trim()
  const body = {
    name: name.value.trim(),
    enabled: enabled.value,
    days: DAY_NAMES.map((d) => d.id).filter((d) => days.value.includes(d)),
    time: time.value,
    timezone: timezone.value,
    job: {
      planning_job_id: kind.value === 'job' ? jobId.value : null,
      zones: kind.value === 'zones' ? zoneIds.value : [],
      pattern: s?.job.pattern ?? null,
    },
    skip_if: {
      raining: canSkip('raining') && raining.value,
      wind_above_ms: canSkip('wind_above_ms') && windText !== '' ? Number(windText) : null,
    },
  }
  saving.value = true
  try {
    const { data } = s
      ? await api.put<Schedule>(`/api/v2/schedules/${encodeURIComponent(s.id)}`, body)
      : await api.post<Schedule>('/api/v2/schedules', body)
    emit('saved', data)
  } catch (e) {
    const f = describeApiFailure(e)
    const list = (e as { response?: { data?: { errors?: unknown } } }).response?.data?.errors
    const placed = f.status === 422 && Array.isArray(list) ? list : []
    let unplaced = placed.length === 0
    for (const err of placed as Array<{ field?: string; message?: string }>) {
      const key = fieldOf(String(err.field ?? ''))
      if (key && err.message) errors[key] = errors[key] ? `${errors[key]} ${err.message}` : err.message
      else unplaced = true
    }
    // Several errors, or one with no field here: the backend's summary sentence at the top too.
    if (unplaced || placed.length > 1) formError.value = failureText(f, 'Schedule not saved')
    void focusFirstError()
  } finally {
    saving.value = false
  }
}

defineExpose({ focus: () => nameRef.value?.focus() })
</script>

<style scoped>
.schedule-form {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
  padding: var(--space-md);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
}
.field {
  display: grid;
  align-content: start;
  gap: var(--space-xs);
  min-width: 0;
  margin: 0;
}
fieldset.field {
  padding: var(--space-sm) var(--space-md) var(--space-md);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
}
legend,
.field > label {
  font-weight: 700;
  font-size: var(--text-label);
}
legend {
  padding: 0 var(--space-xs);
}
.pair {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr));
  gap: var(--space-md);
}
.choices {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-xs) var(--space-md);
}
.choice {
  display: inline-flex;
  align-items: center;
  gap: var(--space-sm);
  min-height: var(--touch-min);
  cursor: pointer;
}
.choice input {
  width: 1.25rem;
  height: 1.25rem;
  accent-color: var(--signal-cyan);
}
.choice:has(input:disabled) {
  cursor: not-allowed;
  color: var(--text-muted);
}
.skip {
  display: grid;
  gap: var(--space-xs);
}
.skip + .skip {
  margin-top: var(--space-sm);
}
.wind {
  max-width: 10rem;
}
.field-error {
  margin: 0;
  color: var(--status-fault-text);
  overflow-wrap: anywhere;
}
.form-control[aria-invalid='true'] {
  border-color: var(--status-fault);
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-sm);
}
</style>
