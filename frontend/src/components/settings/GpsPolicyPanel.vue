<template>
  <section class="t-panel gps-policy" aria-labelledby="gps-policy-title" data-testid="gps-policy">
    <header class="t-panel__head">
      <h3 id="gps-policy-title" class="t-panel__title">GPS policy</h3>
      <StatusBadge
        v-if="policy"
        :tone="gate.tone"
        :text="gate.text"
        prefix="Mission fix gate"
        data-testid="gps-policy-state"
      />
    </header>
    <div class="t-panel__body">
      <div
        v-if="loadError"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="gps-policy-error"
      >
        <p class="t-alert__lead">{{ loadError }}</p>
        <p class="t-text">Nothing is shown as saved while the policy cannot be read.</p>
        <button
          type="button"
          class="t-btn"
          data-testid="gps-policy-retry"
          @click="load"
        >
          Retry
        </button>
      </div>
      <div
        v-else-if="!policy"
        class="t-skeleton"
        role="status"
        data-testid="gps-policy-loading"
      >
        <span class="visually-hidden">Reading the GPS policy…</span>
      </div>

      <template v-if="policy">
        <section class="t-sub" aria-labelledby="gps-effect-title">
          <h4 id="gps-effect-title" class="t-sub__title">What it does</h4>
          <!-- The backend's own sentence, verbatim. -->
          <p class="t-text" data-testid="gps-policy-effect">{{ policy.effect }}</p>
          <ul class="t-list" data-testid="gps-policy-limits-of">
            <li data-testid="gps-policy-fallback">
              While the policy is off, or has never been saved, the fix gate still runs on
              <code>config/limits.yaml</code> (<code>position_max_accuracy_m</code>,
              <code>sensor_loss_grace_s</code>), and the values below do nothing.
            </li>
            <li>
              A mission reads the saved policy at most once a second, so a change reaches a running mission without a
              restart.
            </li>
            <li>
              A pause is a safe stop: levers neutral, blade off, throttle idle. It does not latch the E-stop or stop
              the engine, and the mission waits for the operator to resume it.
            </li>
            <li>A position that carries no accuracy figure is not counted as worse than the limit; it must still be RTK.</li>
            <li>
              The GPS-loss monitor reads the same limits every {{ policy.monitor.check_interval_s }} s. It only
              relabels the status <code>navigation_mode</code> from AUTONOMOUS (set through
              <code>POST /api/v2/nav/mode</code>) to MANUAL; it stops nothing, and no mission reads that label.
            </li>
          </ul>
        </section>

        <section class="t-sub" aria-labelledby="gps-saved-title">
          <h4 id="gps-saved-title" class="t-sub__title">Saved on the mower</h4>
          <dl class="t-kv">
            <dt>Policy</dt>
            <dd data-testid="gps-saved-enabled">{{ savedEnabledText }}</dd>
            <dt>Accuracy limit</dt>
            <dd data-testid="gps-saved-accuracy">{{ fmt(policy.max_accuracy_m) }} m</dd>
            <dt>Hold before pause</dt>
            <dd data-testid="gps-saved-age">{{ fmt(policy.max_fix_age_s) }} s</dd>
            <dt>Last changed</dt>
            <dd data-testid="gps-saved-at">{{ updatedText }}</dd>
          </dl>
        </section>

        <form
          class="t-sub gps-form"
          novalidate
          aria-labelledby="gps-change-title"
          @submit.prevent="save"
        >
          <h4 id="gps-change-title" class="t-sub__title">Change</h4>

          <div class="field">
            <label class="switch" for="gps-enabled">
              <input
                id="gps-enabled"
                v-model="draft.enabled"
                type="checkbox"
                role="switch"
                :aria-invalid="!!errs.enabled"
                :aria-describedby="describedBy('enabled')"
              >
              <span>Use this policy for the fix gate</span>
            </label>
            <p
              v-if="errs.enabled"
              :id="'gps-enabled-error'"
              class="field-error"
              data-testid="gps-error-enabled"
            >
              {{ errs.enabled }}
            </p>
            <AppliesNote id="gps-enabled-applies" :field="spec('enabled')" :schema-state="schemaState" />
          </div>

          <div v-for="f in NUMBER_FIELDS" :key="f.key" class="field">
            <label :for="inputId(f.key)">{{ f.label }} ({{ limits[f.key].unit }})</label>
            <input
              :id="inputId(f.key)"
              v-model.trim="draft[f.key]"
              class="form-control"
              inputmode="decimal"
              autocomplete="off"
              :data-testid="`gps-input-${f.key}`"
              :aria-invalid="!!errs[f.key]"
              :aria-describedby="describedBy(f.key)"
            >
            <p :id="`${inputId(f.key)}-range`" class="t-muted t-small t-text" :data-testid="`gps-range-${f.key}`">
              {{ f.help }} Allowed {{ fmt(limits[f.key].min) }} to {{ fmt(limits[f.key].max) }} {{ limits[f.key].unit }};
              default {{ fmt(limits[f.key].default) }} {{ limits[f.key].unit }}.
            </p>
            <p
              v-if="errs[f.key]"
              :id="`${inputId(f.key)}-error`"
              class="field-error"
              :data-testid="`gps-error-${f.key}`"
            >
              {{ errs[f.key] }}
            </p>
            <AppliesNote :id="`${inputId(f.key)}-applies`" :field="spec(f.key)" :schema-state="schemaState" />
          </div>

          <div class="actions">
            <button
              type="submit"
              class="t-btn"
              :disabled="saving"
              data-testid="gps-policy-save"
            >
              {{ saving ? 'Saving…' : 'Save GPS policy' }}
            </button>
          </div>
          <p
            v-if="saveError"
            class="t-alert"
            data-tone="fault"
            role="alert"
            data-testid="gps-policy-save-error"
          >
            {{ saveError }}
          </p>
          <p
            v-else-if="savedNote"
            class="t-text"
            role="status"
            data-testid="gps-policy-saved"
          >
            {{ savedNote }}
          </p>
        </form>

        <section class="t-sub" aria-labelledby="gps-rtk-title" data-testid="gps-rtk">
          <h4 id="gps-rtk-title" class="t-sub__title">The receiver now</h4>
          <NotAvailable
            v-if="systemStore.dataMode === 'sim'"
            kind="simulated"
            what="GPS data"
            reason="SIM_MODE is on: this reading comes from the simulator, not from the receiver."
            data-testid="gps-rtk-sim"
          />
          <p v-else-if="systemStore.dataMode === 'unknown'" class="t-muted t-small t-text" data-testid="gps-rtk-mode-unknown">
            Not known yet whether this reading is simulated or from the receiver.
          </p>
          <p
            v-if="rtkError"
            class="t-alert"
            data-tone="fault"
            role="alert"
            data-testid="gps-rtk-error"
          >
            {{ rtkError }}
            <button type="button" class="t-btn" @click="loadRtk">Retry</button>
          </p>
          <p v-else-if="!rtk" class="t-muted t-text" role="status">Reading the receiver…</p>
          <dl v-else class="t-kv">
            <dt>RTK status</dt>
            <dd data-testid="gps-rtk-status">{{ rtk.rtk_status || 'not reported' }}</dd>
            <dt>Reported accuracy</dt>
            <dd data-testid="gps-rtk-accuracy">{{ rtk.reading?.accuracy != null ? `${fmt(rtk.reading.accuracy)} m` : 'not reported' }}</dd>
            <dt>Satellites</dt>
            <dd>{{ rtk.satellites ?? rtk.reading?.satellites ?? 'not reported' }}</dd>
            <dt>HDOP</dt>
            <dd>{{ rtk.last_hdop ?? rtk.reading?.hdop ?? 'not reported' }}</dd>
            <dt>Read</dt>
            <dd>{{ rtkReadAt }}</dd>
          </dl>
          <p class="t-muted t-small t-text">
            As the receiver reports it (the same read as the
            <router-link to="/rtk">RTK page</router-link>). The fix gate judges the position the navigation service
            was last fed, not this reading directly.
            <button
              type="button"
              class="t-btn t-btn--inline"
              data-testid="gps-rtk-refresh"
              @click="loadRtk"
            >
              Refresh
            </button>
          </p>
        </section>
      </template>
    </div>
  </section>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed, onMounted, reactive, ref } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import { useSystemStore } from '@/stores/system'
import type { RtkDiagnosticsResponse, RtkGpsBlock } from '@/types/rtk'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import AppliesNote from './AppliesNote.vue'
import { rejection, type SchemaField, type SchemaState } from './settingsSchema'

// Ground truth: backend/src/api/routers/settings.py (/settings/gps-policy), backend/src/nav/fix_limits.py
// (FixLimitsCache: the mission fix gate uses a saved, enabled policy, else config/limits.yaml) and
// backend/src/nav/gps_degradation.py (GPSDegradationMonitor._tick, the status label).
type NumberKey = 'max_accuracy_m' | 'max_fix_age_s'
interface Limit {
  min: number
  max: number
  default: number
  unit: string
}
export interface GpsPolicy {
  max_accuracy_m: number
  max_fix_age_s: number
  enabled: boolean
  limits: Record<NumberKey, Limit>
  applies: string
  effect: string
  monitor: { check_interval_s: number }
  updated_at: string | null
}

const props = defineProps<{
  /** GET /settings/schema groups.gps_policy.fields; empty until it loads. */
  fields: SchemaField[]
  schemaState: SchemaState
}>()

const ENDPOINT = '/api/v2/settings/gps-policy'
const NUMBER_FIELDS: Array<{ key: NumberKey; label: string; help: string }> = [
  {
    key: 'max_accuracy_m',
    label: 'Accuracy limit',
    help: 'A position whose reported accuracy is larger (worse) than this cannot drive: the levers are held at neutral.',
  },
  {
    key: 'max_fix_age_s',
    label: 'Hold before pause',
    help: 'How long a lost or degraded position holds the levers at neutral before the mission pauses.',
  },
]
const KEYS = ['enabled', 'max_accuracy_m', 'max_fix_age_s']

const api = useApiService()
const systemStore = useSystemStore()

const policy = ref<GpsPolicy | null>(null)
const loadError = ref<string | null>(null)
const draft = reactive<{ enabled: boolean; max_accuracy_m: string; max_fix_age_s: string }>({
  enabled: true,
  max_accuracy_m: '',
  max_fix_age_s: '',
})
const errs = ref<Record<string, string>>({})
const saving = ref(false)
const saveError = ref<string | null>(null)
const savedNote = ref<string | null>(null)

const limits = computed(() => policy.value!.limits)

// The gate uses this policy only when it is on AND was saved: an unsaved default never loosens
// config/limits.yaml (FixLimitsCache.get), so "on" alone is not "in force".
const inForce = computed(() => !!policy.value?.enabled && !!policy.value?.updated_at)
const gate = computed<{ tone: 'signal' | 'warn'; text: string }>(() => {
  if (inForce.value) return { tone: 'signal', text: 'In force' }
  return { tone: 'warn', text: policy.value?.enabled ? 'Not saved: config limits' : 'Off: config limits' }
})
const savedEnabledText = computed(() => {
  if (inForce.value) return 'On: the mission fix gate uses these values'
  if (policy.value?.enabled) return 'On, but never saved: the gate uses config/limits.yaml'
  return 'Off: the gate uses config/limits.yaml'
})

function isPolicy(body: unknown): body is GpsPolicy {
  const b = body as GpsPolicy
  return (
    !!b &&
    typeof b.max_accuracy_m === 'number' &&
    typeof b.max_fix_age_s === 'number' &&
    typeof b.enabled === 'boolean' &&
    !!b.limits?.max_accuracy_m &&
    !!b.limits?.max_fix_age_s
  )
}

function show(body: GpsPolicy) {
  policy.value = body
  draft.enabled = body.enabled
  draft.max_accuracy_m = String(body.max_accuracy_m)
  draft.max_fix_age_s = String(body.max_fix_age_s)
}

async function read(): Promise<GpsPolicy> {
  const body = (await api.get(ENDPOINT)).data
  if (!isPolicy(body)) throw new Error('not a GPS policy')
  return body
}

async function load() {
  loadError.value = null
  try {
    show(await read())
  } catch (e) {
    policy.value = null
    loadError.value =
      e instanceof Error && e.message === 'not a GPS policy'
        ? 'The mower answered, but not with a GPS policy.'
        : failureMessage(e, 'Could not read the GPS policy')
  }
}

function spec(key: string): SchemaField | null {
  return props.fields.find((f) => f.key === key) ?? null
}
function inputId(key: string) {
  return `gps-${key.replace(/_/g, '-')}`
}
function describedBy(key: string) {
  const id = key === 'enabled' ? 'gps-enabled' : inputId(key)
  return [key === 'enabled' ? null : `${id}-range`, errs.value[key] ? `${id}-error` : null, `${id}-applies`]
    .filter(Boolean)
    .join(' ')
}

function fmt(n: number) {
  return String(Number(n.toFixed(3)))
}

const updatedText = computed(() => {
  const at = policy.value?.updated_at
  if (!at) return 'Never: these are the backend defaults, not in force'
  const d = new Date(at)
  return Number.isNaN(d.getTime()) ? at : d.toLocaleString()
})

/** Client check, from the backend's own `limits`; the backend checks again. */
function validate(): Record<string, number> | null {
  const next: Record<string, string> = {}
  const values: Record<string, number> = {}
  for (const { key } of NUMBER_FIELDS) {
    const lim = limits.value[key]
    const raw = draft[key]
    const n = raw === '' ? NaN : Number(raw)
    if (!Number.isFinite(n) || n < lim.min || n > lim.max) {
      next[key] = `Enter a number from ${fmt(lim.min)} to ${fmt(lim.max)} ${lim.unit}.`
    } else {
      values[key] = n
    }
  }
  errs.value = next
  return Object.keys(next).length ? null : values
}

async function save() {
  savedNote.value = null
  saveError.value = null
  const values = validate()
  if (!values || saving.value) return
  saving.value = true
  try {
    await api.put(ENDPOINT, { enabled: draft.enabled, ...values })
  } catch (e) {
    const r = rejection(e, 'Not saved', KEYS)
    errs.value = r.byField
    saveError.value = r.general
    saving.value = false
    return
  }
  try {
    // Show what the backend now holds, not what was sent.
    show(await read())
    const p = policy.value!
    savedNote.value = `Saved. The mower now holds ${fmt(p.max_accuracy_m)} m and ${fmt(p.max_fix_age_s)} s, policy ${
      p.enabled ? 'on; a running mission uses them within a second' : 'off; the fix gate uses config/limits.yaml'
    }.`
  } catch (e) {
    saveError.value = failureMessage(e, 'Saved, but it could not be read back')
  } finally {
    saving.value = false
  }
}

// --- the receiver now: the same read as RtkDiagnosticsPanel ---
const rtk = ref<RtkGpsBlock | null>(null)
const rtkError = ref<string | null>(null)
const rtkAt = ref<number | null>(null)
const rtkReadAt = computed(() => (rtkAt.value ? new Date(rtkAt.value).toLocaleTimeString() : 'never'))

async function loadRtk() {
  try {
    const data = (await api.get<RtkDiagnosticsResponse>('/api/v2/sensors/gps/rtk/diagnostics')).data
    if (!data || typeof data !== 'object' || !('gps' in data)) {
      rtkError.value = 'The mower answered, but not with RTK diagnostics.'
      return
    }
    rtk.value = data.gps
    rtkAt.value = Date.now()
    rtkError.value = null
  } catch (e) {
    rtkError.value = failureMessage(e, 'Could not read the receiver')
  }
}

onMounted(() => {
  void load()
  void loadRtk()
})

defineExpose({ load, save, draft, policy })
</script>

<style scoped>
/* Each field's applies note must read as the end of that field, not the start of the next. */
.gps-form {
  gap: var(--space-lg);
}
.field {
  display: grid;
  gap: var(--space-xs);
  min-width: 0;
}
.field label {
  font-weight: 700;
}
.field .form-control {
  width: 100%;
  max-width: 16rem;
  min-height: var(--touch-min);
  padding: 0 var(--space-sm);
  font-size: 1rem;
  color: var(--text);
  background: var(--surface-0);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
}
.field .form-control:focus-visible {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: var(--focus-ring-offset);
}
.field .form-control[aria-invalid='true'] {
  border-color: var(--status-fault);
}
.switch {
  display: inline-flex;
  align-items: center;
  gap: var(--space-sm);
  min-height: var(--touch-min);
  cursor: pointer;
}
.switch input {
  width: 1.25rem;
  height: 1.25rem;
  accent-color: var(--signal-cyan);
}
.field-error {
  margin: 0;
  color: var(--status-fault-text);
  overflow-wrap: anywhere;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-sm);
}
.t-btn--inline {
  margin-left: var(--space-sm);
  vertical-align: middle;
}
.t-alert .t-btn {
  margin-left: var(--space-sm);
}
</style>
