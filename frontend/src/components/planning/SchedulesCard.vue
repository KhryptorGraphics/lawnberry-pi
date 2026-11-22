<template>
  <div class="schedules">
    <section class="t-panel" aria-labelledby="schedules-title" data-testid="schedules-card">
      <header class="t-panel__head">
        <h2 id="schedules-title" class="t-panel__title">Schedules</h2>
        <button
          v-if="loaded && !error && editing !== 'new'"
          type="button"
          class="t-btn"
          data-testid="schedule-new"
          @click="editing = 'new'"
        >
          New schedule
        </button>
      </header>
      <div class="t-panel__body">
        <p class="t-alert" data-tone="signal" data-testid="schedules-statement">
          <span class="t-alert__lead">{{ statement }}</span>
          At the time you set, a reminder appears at the top of every page. You start the job yourself,
          with its Start button under Current Jobs, and the usual checks apply.
        </p>

        <p
          v-if="error"
          class="t-alert"
          data-tone="fault"
          role="alert"
          data-testid="schedules-error"
        >
          {{ error }}
          <button type="button" class="t-btn" @click="load">Retry</button>
        </p>
        <p v-else-if="!loaded" class="t-muted t-text" role="status">Reading the schedules from the mower…</p>

        <template v-else>
          <ScheduleForm
            v-if="editing === 'new'"
            :schedule="null"
            :options="options"
            :default-timezone="defaultTimezone"
            :jobs="jobs"
            :zones="zones"
            @saved="onSaved"
            @cancel="editing = null"
          />

          <div v-if="!schedules.length && editing !== 'new'" class="t-text" data-testid="schedules-empty">
            <p class="t-text"><strong>No schedules yet.</strong></p>
            <p class="t-muted t-text">
              A schedule names the days and the time to mow, and a planning job or zones. At that time the
              dashboard reminds you; nothing moves until you press Start.
            </p>
          </div>

          <ul v-if="schedules.length" class="list" role="list">
            <li
              v-for="sch in schedules"
              :key="sch.id"
              class="item"
              :data-testid="`schedule-${sch.id}`"
            >
              <ScheduleForm
                v-if="editing === sch.id"
                :schedule="sch"
                :options="options"
                :default-timezone="defaultTimezone"
                :jobs="jobs"
                :zones="zones"
                @saved="onSaved"
                @cancel="editing = null"
              />
              <template v-else>
                <div class="item-head">
                  <h3 class="t-sub__title">{{ sch.name }}</h3>
                  <span class="tag" :data-tone="sch.enabled ? 'ok' : 'unknown'">{{ sch.enabled ? 'Enabled' : 'Disabled' }}</span>
                </div>
                <dl class="t-kv">
                  <dt>When</dt>
                  <dd>{{ daysText(sch.days) }} at {{ sch.time }} {{ sch.timezone }}</dd>
                  <dt>Mows</dt>
                  <dd>{{ jobText(sch.job) }}</dd>
                  <dt>Next reminder</dt>
                  <dd :data-testid="`schedule-next-${sch.id}`">
                    <template v-if="sch.next_run">
                      {{ inZone(sch.next_run.utc, sch.next_run.timezone) }}, {{ relativeTo(sch.next_run.utc, now()) }}
                    </template>
                    <template v-else>None: the schedule is disabled.</template>
                  </dd>
                </dl>
                <div class="actions">
                  <label class="toggle">
                    <input
                      type="checkbox"
                      :checked="sch.enabled"
                      :disabled="!!pending[sch.id]"
                      :data-testid="`schedule-enabled-${sch.id}`"
                      @change="setEnabled(sch, $event.target as HTMLInputElement)"
                    >
                    Enabled
                  </label>
                  <button
                    type="button"
                    class="t-btn"
                    :disabled="!!pending[sch.id]"
                    @click="editing = sch.id"
                  >
                    Edit
                  </button>
                  <button
                    type="button"
                    class="t-btn"
                    data-tone="warn"
                    :disabled="!!pending[sch.id]"
                    :data-testid="`schedule-delete-${sch.id}`"
                    @click="remove(sch)"
                  >
                    Delete
                  </button>
                </div>
                <p
                  v-if="itemError[sch.id]"
                  class="t-alert"
                  data-tone="fault"
                  role="alert"
                >
                  {{ itemError[sch.id] }}
                </p>
              </template>
            </li>
          </ul>
        </template>
      </div>
    </section>

    <section
      v-if="options"
      class="t-panel"
      aria-labelledby="window-title"
      data-testid="due-window"
    >
      <header class="t-panel__head">
        <h2 id="window-title" class="t-panel__title">Reminder window</h2>
      </header>
      <form class="t-panel__body" novalidate @submit.prevent="saveWindow">
        <p class="t-muted t-text">
          How long a reminder stays open after its time. After that it is marked expired and can no longer be
          started from the reminder.
        </p>
        <div class="window">
          <label for="due-window-minutes">Minutes ({{ options.due_window_minutes.min }} to {{ options.due_window_minutes.max }})</label>
          <input
            id="due-window-minutes"
            v-model.number="windowMinutes"
            type="number"
            class="form-control"
            :min="options.due_window_minutes.min"
            :max="options.due_window_minutes.max"
            step="1"
            :aria-invalid="!!windowError"
            :aria-describedby="windowError ? 'due-window-error' : undefined"
          >
          <button
            type="submit"
            class="t-btn"
            :disabled="windowSaving"
            data-testid="due-window-save"
          >
            Save
          </button>
        </div>
        <p
          v-if="windowError"
          id="due-window-error"
          class="field-error"
          data-testid="due-window-error"
        >
          {{ windowError }}
        </p>
        <p v-else-if="windowSaved" class="t-text" role="status">Saved. Reminders stay open for {{ windowSaved }} minutes.</p>
      </form>
    </section>

    <section class="t-panel" aria-labelledby="reminders-title" data-testid="due-history">
      <header class="t-panel__head">
        <h2 id="reminders-title" class="t-panel__title">Recent reminders</h2>
      </header>
      <div class="t-panel__body">
        <p
          v-if="reminders.error"
          class="t-alert"
          data-tone="fault"
          role="alert"
        >
          {{ reminders.error }}
        </p>
        <p v-if="!reminders.loaded" class="t-muted t-text" role="status">Reading the reminders…</p>
        <p v-else-if="!reminders.history.length" class="t-text" data-testid="due-history-empty">
          No reminders yet. Each time a schedule comes due, it is listed here with what happened to it.
        </p>
        <ul v-else class="list" role="list">
          <li
            v-for="r in reminders.history"
            :key="r.id"
            class="reminder"
            :data-testid="`reminder-${r.id}`"
          >
            <span class="tag" :data-tone="TONE[r.status]">{{ DUE_STATUS_WORDS[r.status] ?? r.status }}</span>
            <span>{{ r.schedule_name }}, due {{ inZone(r.due_at_utc, r.timezone) }}</span>
            <span v-if="r.note" class="t-muted t-small">{{ r.note }}</span>
          </li>
        </ul>
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { onMounted, reactive, ref } from 'vue'
import { useApiService } from '@/services/api'
import { useConfirmStore } from '@/stores/confirm'
import { failureMessage, describeApiFailure } from '@/utils/apiError'
import {
  DUE_STATUS_WORDS,
  SCHEDULES_STATEMENT,
  inZone,
  relativeTo,
  useSchedulesStore,
  type DueStatus,
  type Schedule,
  type ScheduleJob,
  type ScheduleOptions,
} from '@/stores/schedules'
import ScheduleForm from './ScheduleForm.vue'

const props = defineProps<{
  /** GET /planning/jobs (names, for the form and the list). */
  jobs: Array<{ id: string; name: string }>
  /** The saved map's zones. */
  zones: Array<{ id: string; name: string }>
}>()

const api = useApiService()
const confirmStore = useConfirmStore()
const reminders = useSchedulesStore()

const schedules = ref<Schedule[]>([])
const options = ref<ScheduleOptions | null>(null)
const statement = ref(SCHEDULES_STATEMENT)
const defaultTimezone = ref('UTC')
const loaded = ref(false)
const error = ref<string | null>(null)
const editing = ref<string | null>(null) // 'new', a schedule id, or null
const pending = reactive<Record<string, boolean>>({})
const itemError = reactive<Record<string, string | null>>({})
let skewMs = 0 // the mower's clock minus this browser's, so "in 3 hours" is the mower's
const now = () => Date.now() + skewMs

const windowMinutes = ref<number | string>('')
const windowError = ref<string | null>(null)
const windowSaved = ref<number | null>(null)
const windowSaving = ref(false)

const TONE: Record<DueStatus, string> = {
  due: 'warn', acknowledged: 'warn', started: 'ok', skipped: 'unknown', expired: 'unknown', missed: 'fault',
}
const DAY_LABEL: Record<string, string> = { mon: 'Mon', tue: 'Tue', wed: 'Wed', thu: 'Thu', fri: 'Fri', sat: 'Sat', sun: 'Sun' }
const daysText = (days: string[]) => (days.length === 7 ? 'Every day' : days.map((d) => DAY_LABEL[d] ?? d).join(', '))

function jobText(job: ScheduleJob): string {
  if (job.planning_job_id) {
    const found = props.jobs.find((j) => j.id === job.planning_job_id)
    return found ? `Planning job "${found.name || found.id}"` : `Planning job ${job.planning_job_id} (no longer on the mower)`
  }
  const names = job.zones.map((z) => props.zones.find((m) => m.id === z)?.name ?? z)
  return names.length ? `Zones: ${names.join(', ')}` : 'Nothing chosen'
}

async function load() {
  error.value = null
  try {
    const [list, opts] = await Promise.all([
      api.get<{ schedules?: Schedule[]; server_time_utc?: string; default_timezone?: string; statement?: string }>('/api/v2/schedules'),
      api.get<ScheduleOptions>('/api/v2/schedules/options'),
    ])
    schedules.value = Array.isArray(list.data?.schedules) ? list.data.schedules : []
    statement.value = list.data?.statement || SCHEDULES_STATEMENT
    defaultTimezone.value = list.data?.default_timezone || opts.data?.default_timezone || 'UTC'
    const server = Date.parse(list.data?.server_time_utc ?? '')
    skewMs = Number.isFinite(server) ? server - Date.now() : 0
    options.value = opts.data?.due_window_minutes && opts.data?.skip_if ? opts.data : null
    if (options.value) windowMinutes.value = options.value.due_window_minutes.value
  } catch (e) {
    error.value = failureMessage(e, 'Schedules not read')
  } finally {
    loaded.value = true
  }
}

function onSaved(saved: Schedule) {
  const i = schedules.value.findIndex((x) => x.id === saved.id)
  schedules.value = i < 0 ? [...schedules.value, saved] : schedules.value.map((x) => (x.id === saved.id ? saved : x))
  editing.value = null
}

async function setEnabled(sch: Schedule, box: HTMLInputElement) {
  const enabled = box.checked
  pending[sch.id] = true
  itemError[sch.id] = null
  try {
    const { data } = await api.patch<Schedule>(`/api/v2/schedules/${encodeURIComponent(sch.id)}`, { enabled })
    onSaved(data)
  } catch (e) {
    itemError[sch.id] = failureMessage(e, enabled ? 'Not enabled' : 'Not disabled')
    box.checked = sch.enabled // back to what the backend holds
  } finally {
    pending[sch.id] = false
  }
}

async function remove(sch: Schedule) {
  const ok = await confirmStore.ask({
    title: `Delete "${sch.name}"?`,
    message: 'The schedule and its future reminders are removed. Reminders already raised stay in the list below.',
    confirmLabel: 'Delete schedule',
    cancelLabel: 'Keep it',
  })
  if (!ok) return
  pending[sch.id] = true
  itemError[sch.id] = null
  try {
    await api.delete(`/api/v2/schedules/${encodeURIComponent(sch.id)}`)
    schedules.value = schedules.value.filter((x) => x.id !== sch.id)
  } catch (e) {
    itemError[sch.id] = failureMessage(e, 'Not deleted')
  } finally {
    pending[sch.id] = false
  }
}

async function saveWindow() {
  windowError.value = null
  windowSaved.value = null
  const o = options.value!.due_window_minutes
  const v = windowMinutes.value
  if (typeof v !== 'number' || !Number.isInteger(v) || v < o.min || v > o.max) {
    windowError.value = `Enter a whole number of minutes from ${o.min} to ${o.max}.`
    return
  }
  windowSaving.value = true
  try {
    const { data } = await api.put<{ due_window_minutes: number }>('/api/v2/schedules/settings', { due_window_minutes: v })
    windowSaved.value = data?.due_window_minutes ?? v
  } catch (e) {
    const f = describeApiFailure(e)
    const list = (e as { response?: { data?: { errors?: Array<{ message?: string }> } } }).response?.data?.errors
    windowError.value = f.status === 422 && list?.[0]?.message ? list[0].message : failureMessage(e, 'Not saved')
  } finally {
    windowSaving.value = false
  }
}

onMounted(load)
</script>

<style scoped>
.schedules {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
}
.list {
  display: grid;
  gap: var(--space-md);
  margin: 0;
  padding: 0;
  list-style: none;
}
.item {
  display: grid;
  gap: var(--space-sm);
  min-width: 0;
  padding: var(--space-md);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
}
.item-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-sm);
}
.tag {
  padding: 0 var(--space-sm);
  color: var(--tone);
  border: 1px solid var(--tone);
  border-radius: var(--radius-sm);
  font-size: var(--text-small);
  font-weight: 700;
  letter-spacing: var(--tracking-label);
  text-transform: uppercase;
  white-space: nowrap;
}
.tag[data-tone='unknown'] {
  border-style: dashed;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-sm);
}
.toggle {
  display: inline-flex;
  align-items: center;
  gap: var(--space-sm);
  min-height: var(--touch-min);
  padding-right: var(--space-sm);
  cursor: pointer;
}
.toggle input {
  width: 1.25rem;
  height: 1.25rem;
  accent-color: var(--signal-cyan);
}
.window {
  display: flex;
  flex-wrap: wrap;
  align-items: end;
  gap: var(--space-sm) var(--space-md);
}
.window label {
  flex-basis: 100%;
  font-weight: 700;
  font-size: var(--text-label);
}
.window .form-control {
  width: 8rem;
}
.field-error {
  margin: 0;
  color: var(--status-fault-text);
}
.reminder {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: var(--space-xs) var(--space-sm);
  padding-bottom: var(--space-sm);
  border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.2);
  overflow-wrap: anywhere;
}
.reminder .t-small {
  flex-basis: 100%;
}
.t-alert .t-btn {
  margin-left: var(--space-sm);
}
</style>
