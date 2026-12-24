<template>
  <section class="t-panel coverage" aria-labelledby="coverage-title" data-testid="coverage-panel">
    <header class="t-panel__head">
      <h2 id="coverage-title" class="t-panel__title">Coverage plan preview</h2>
    </header>
    <div class="t-panel__body">
      <p class="t-text t-muted t-small">
        Plans a path on paper from the map saved on the mower. It starts nothing and saves nothing.
      </p>
      <p
        v-if="unsaved"
        class="t-alert"
        data-tone="warn"
        role="status"
        data-testid="coverage-unsaved"
      >
        The editor has unsaved changes. The preview uses the map saved on the mower, not what is drawn now.
      </p>

      <p
        v-if="loadError"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="coverage-load-error"
      >
        {{ loadError }}
        <button type="button" class="t-btn" @click="loadPatterns">Retry</button>
      </p>
      <p v-else-if="!registry" class="t-muted t-text" role="status">Reading the planner's patterns…</p>

      <form
        v-if="registry"
        class="form"
        novalidate
        @submit.prevent="preview"
      >
        <div class="grid">
          <label for="coverage-zone">Zone
            <select
              id="coverage-zone"
              v-model="zoneId"
              class="form-control"
              data-testid="coverage-zone"
              :aria-invalid="!!fieldError('zone_id')"
              :aria-describedby="fieldError('zone_id') ? 'coverage-err-zone_id' : undefined"
            >
              <option value="">Whole yard</option>
              <option v-for="z in zones" :key="z.id" :value="z.id">{{ z.name }}</option>
            </select>
            <span
              v-if="fieldError('zone_id')"
              id="coverage-err-zone_id"
              class="field-error"
              role="alert"
              data-testid="coverage-error-zone_id"
            >
              {{ sentence(fieldError('zone_id')!) }}
            </span>
          </label>

          <label for="coverage-pattern">Pattern
            <select
              id="coverage-pattern"
              v-model="patternId"
              class="form-control"
              data-testid="coverage-pattern"
              :aria-invalid="!!fieldError('pattern')"
              :aria-describedby="fieldError('pattern') ? 'coverage-err-pattern' : undefined"
            >
              <option
                v-for="p in registry.patterns"
                :key="p.id"
                :value="p.id"
                :disabled="!canPreview(p)"
              >
                {{ p.name }}{{ canPreview(p) ? '' : ' (not available)' }}
              </option>
            </select>
            <span
              v-if="fieldError('pattern')"
              id="coverage-err-pattern"
              class="field-error"
              role="alert"
              data-testid="coverage-error-pattern"
            >
              {{ sentence(fieldError('pattern')!) }}
            </span>
          </label>
        </div>
        <ul v-if="unavailable.length" class="t-list t-muted t-small" data-testid="coverage-unavailable-patterns">
          <li v-for="p in unavailable" :key="p.id">
            <NotAvailable
              compact
              kind="not-available"
              :what="p.name"
              :reason="p.reason || 'The preview cannot compute this pattern.'"
            />
          </li>
        </ul>

        <div v-if="selected" class="grid">
          <label v-for="param in selected.parameters" :key="param.name" :for="`coverage-${param.name}`">
            {{ labelFor(param.name) }} ({{ param.unit }})
            <input
              :id="`coverage-${param.name}`"
              v-model.trim="values[param.name]"
              type="number"
              step="any"
              inputmode="decimal"
              class="form-control"
              :min="param.min"
              :max="param.max"
              :placeholder="String(param.default)"
              :data-testid="`coverage-param-${param.name}`"
              :aria-invalid="!!fieldError(param.name)"
              :aria-describedby="`coverage-hint-${param.name}${fieldError(param.name) ? ` coverage-err-${param.name}` : ''}`"
            >
            <span :id="`coverage-hint-${param.name}`" class="t-muted t-small">
              {{ param.name }}: {{ param.min }} to {{ param.max }} {{ param.unit }}, default {{ param.default }}
              {{ param.unit }}. {{ param.description }}
            </span>
            <span
              v-if="fieldError(param.name)"
              :id="`coverage-err-${param.name}`"
              class="field-error"
              role="alert"
              :data-testid="`coverage-error-${param.name}`"
            >
              {{ sentence(fieldError(param.name)!) }}
            </span>
          </label>

          <label for="coverage-speed">Ground speed (m/s)
            <input
              id="coverage-speed"
              v-model.trim="speed"
              type="number"
              step="any"
              inputmode="decimal"
              class="form-control"
              :min="SPEED_RANGE[0]"
              :max="SPEED_RANGE[1]"
              data-testid="coverage-speed"
              :aria-invalid="!!fieldError('ground_speed_ms')"
              :aria-describedby="`coverage-hint-speed${fieldError('ground_speed_ms') ? ' coverage-err-ground_speed_ms' : ''}`"
            >
            <span id="coverage-hint-speed" class="t-muted t-small">
              ground_speed_ms: {{ SPEED_RANGE[0] }} to {{ SPEED_RANGE[1] }} m/s. Empty uses the planner's
              default; the speed used is shown with the result.
            </span>
            <span
              v-if="fieldError('ground_speed_ms')"
              id="coverage-err-ground_speed_ms"
              class="field-error"
              role="alert"
              data-testid="coverage-error-ground_speed_ms"
            >
              {{ sentence(fieldError('ground_speed_ms')!) }}
            </span>
          </label>
        </div>
        <div class="actions">
          <button
            type="submit"
            class="t-btn"
            data-testid="coverage-preview"
            :disabled="!selected || !canPreview(selected) || pending"
          >
            Preview
          </button>
          <button
            v-if="plan || errors.length"
            type="button"
            class="t-btn"
            data-testid="coverage-clear"
            @click="reset"
          >
            Clear preview
          </button>
          <span v-if="pending" class="t-muted t-small" role="status">Computing the plan…</span>
          <span v-else-if="armed" class="t-muted t-small">Changes re-run the preview.</span>
        </div>

        <ul v-if="registry.unsupported_parameters.length" class="t-list t-muted t-small" data-testid="coverage-unsupported">
          <li v-for="u in registry.unsupported_parameters" :key="u.name">
            Not supported by the planner: {{ u.name }} - {{ u.reason }}
          </li>
        </ul>
      </form>

      <div
        v-for="e in panelErrors"
        :key="e.code + e.message"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="coverage-error"
      >
        {{ sentence(e) }}
      </div>

      <div
        v-if="plan"
        class="results"
        data-testid="coverage-results"
        aria-live="polite"
      >
        <p class="t-text statement" data-testid="coverage-statement">{{ statement }}</p>
        <p
          class="t-alert"
          :data-tone="plan.left_out.length ? 'warn' : 'signal'"
          data-testid="coverage-summary"
        >
          {{ plan.summary }}
        </p>
        <dl class="t-kv">
          <dt>Zones planned</dt>
          <dd>{{ zoneNames }}</dd>
          <dt>Passes</dt>
          <dd data-testid="coverage-rows">{{ plan.rows }}</dd>
          <dt>Length of the passes</dt>
          <dd data-testid="coverage-length">{{ formatLength(plan.length_m, units) }}</dd>
          <template v-if="plan.travel_length_m != null">
            <dt>With moves between passes</dt>
            <dd data-testid="coverage-travel">{{ formatLength(plan.travel_length_m, units) }}</dd>
          </template>
          <dt>Area</dt>
          <dd data-testid="coverage-area">{{ formatArea(plan.area_m2, units) }}, the boundary less its exclusions</dd>
          <dt>Mowed</dt>
          <dd data-testid="coverage-share">
            {{ plan.share_percent }} % of the mowable area: {{ formatArea(plan.cut_m2, units) }} of
            {{ formatArea(plan.mowable_m2, units) }}
          </dd>
          <dt>Time for the passes</dt>
          <dd data-testid="coverage-time">{{ formatDuration(plan.estimated_time_s) }} at {{ plan.ground_speed_ms }} m/s</dd>
          <dt>Spacing used</dt>
          <dd>{{ plan.parameters.spacing_m }} m ({{ plan.parameters.spacing_source }})</dd>
          <dt>Pass angle</dt>
          <dd>{{ plan.parameters.angle_deg }} deg</dd>
          <dt>Same as a mission</dt>
          <dd data-testid="coverage-match">
            {{ plan.matches_mission_path
              ? 'Yes: a mission on the saved map would drive this path.'
              : 'No: a mission would drive a different path. Missions always use the default spacing at angle 0.' }}
          </dd>
        </dl>
        <p
          v-if="plan.truncated"
          class="t-alert"
          data-tone="warn"
          data-testid="coverage-truncated"
        >
          Truncated: the map shows the first {{ plan.path.length }} of {{ plan.path_points_total ?? 'more' }} points.
        </p>
        <div v-if="plan.notes.length" class="t-sub">
          <h3 class="t-sub__title">Planner notes</h3>
          <ul class="t-list t-small" data-testid="coverage-notes">
            <li v-for="n in plan.notes" :key="n">{{ n }}</li>
          </ul>
        </div>
      </div>
    </div>
  </section>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { storeToRefs } from 'pinia'
import { useMapStore } from '@/stores/map'
import { usePreferencesStore } from '@/stores/preferences'
import { failureMessage } from '@/utils/apiError'
import {
  RECOVERY,
  canPreview,
  fetchPatterns,
  formatArea,
  formatDuration,
  formatLength,
  useCoveragePreview,
  type CoverageError,
  type CoveragePatterns,
} from '@/composables/useCoveragePreview'

defineProps<{
  /** The editor or the store holds edits that are not saved on the mower. */
  unsaved: boolean
}>()
const emit = defineEmits<{ (e: 'path', path: Array<[number, number]>): void }>()

// The ground-speed range is the backend's (coverage.py _SPEED); the registry does not list it.
const SPEED_RANGE = [0.1, 3.0] as const
const DEBOUNCE_MS = 400

const mapStore = useMapStore()
const { unitSystem: units } = storeToRefs(usePreferencesStore())
const { plan, statement, errors, pending, request, clear } = useCoveragePreview()

const registry = ref<CoveragePatterns | null>(null)
const loadError = ref<string | null>(null)
const zoneId = ref('')
const patternId = ref('')
// v-model on type="number" gives a number, or '' when the field is empty.
const values = ref<Record<string, number | string>>({})
const speed = ref<number | string>('')
/** True from the first Preview press until Clear or a zone/pattern change. */
const armed = ref(false)
let timer: ReturnType<typeof setTimeout> | null = null

// What a mission can mow by itself: each boundary and each mowing zone.
const zones = computed(() => {
  const c = mapStore.configuration
  const drawn = [c?.boundary_zone, ...(c?.mowing_zones ?? [])]
    .filter((z) => z?.polygon?.length)
    .map((z) => ({ id: z!.id, name: z!.name || z!.id }))
  const lawns = mapStore.otherBoundaries.map((z) => ({ id: z.zone_id ?? '', name: z.name || z.zone_id || '' }))
  return [...drawn, ...lawns.filter((z) => z.id)]
})
const selected = computed(() => registry.value?.patterns.find((p) => p.id === patternId.value) ?? null)
const unavailable = computed(() => registry.value?.patterns.filter((p) => !canPreview(p)) ?? [])
const zoneNames = computed(() =>
  (plan.value?.zone_ids ?? []).map((id) => zones.value.find((z) => z.id === id)?.name ?? id).join(', ')
)

const controlFields = computed(
  () => new Set(['zone_id', 'pattern', 'ground_speed_ms', ...(selected.value?.parameters.map((p) => p.name) ?? [])])
)
const fieldError = (field: string) => errors.value.find((e) => e.field === field) ?? null
const panelErrors = computed(() => errors.value.filter((e) => !e.field || !controlFields.value.has(e.field)))
const sentence = (e: CoverageError) => [e.message, RECOVERY[e.code]].filter(Boolean).join(' ')

/** "spacing_m" -> "Spacing": the unit is shown beside it. */
const labelFor = (name: string) => {
  const words = name.replace(/_(m|deg|ms)$/, '').replace(/_/g, ' ')
  return words.charAt(0).toUpperCase() + words.slice(1)
}

// Empty is null: the backend then uses its default. Nothing is clamped here.
const num = (raw: number | string | undefined): number | null => {
  if (raw === undefined || raw === '') return null
  const n = Number(raw)
  return Number.isFinite(n) ? n : null
}

async function loadPatterns() {
  loadError.value = null
  try {
    const body = await fetchPatterns()
    registry.value = body
    const usable = body.patterns.filter(canPreview)
    patternId.value = (usable.find((p) => p.used_by_missions) ?? usable[0] ?? body.patterns[0])?.id ?? ''
  } catch (e) {
    loadError.value = failureMessage(e, "Could not read the planner's patterns")
  }
}

function preview() {
  if (timer) clearTimeout(timer)
  timer = null
  const p = selected.value
  if (!p || !canPreview(p)) return
  armed.value = true
  const v = values.value
  void request({
    zone_id: zoneId.value || null,
    pattern: p.id,
    spacing_m: num(v.spacing_m),
    overlap: num(v.overlap),
    angle_deg: num(v.angle_deg),
    ground_speed_ms: num(speed.value),
  })
}

function reset() {
  if (timer) clearTimeout(timer)
  timer = null
  armed.value = false
  clear()
}

watch([zoneId, patternId], reset)
watch(
  [values, speed],
  () => {
    if (!armed.value) return
    if (timer) clearTimeout(timer)
    timer = setTimeout(preview, DEBOUNCE_MS)
  },
  { deep: true }
)
watch(plan, (p) => emit('path', p?.path ?? []))

onMounted(loadPatterns)
onBeforeUnmount(() => {
  if (timer) clearTimeout(timer)
})
</script>

<style scoped>
.coverage {
  margin-bottom: var(--space-md);
}
.form {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr));
  gap: var(--space-md);
}
.grid label {
  display: grid;
  align-content: start;
  gap: var(--space-xs);
  min-width: 0;
  font-size: var(--text-label);
  font-weight: 700;
}
.grid label > span {
  font-weight: 400;
}
.grid .form-control {
  min-height: var(--touch-min);
  width: 100%;
  font-size: 1rem;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-sm) var(--space-md);
}
.field-error {
  color: var(--status-fault-text);
}
.results {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
}
.statement {
  font-weight: 700;
}
/* The panel is a narrow column beside the map: label over value reads better than two columns. */
.results .t-kv {
  grid-template-columns: minmax(0, 1fr);
  gap: 0;
}
.results .t-kv dd {
  margin-bottom: var(--space-sm);
}
.t-alert .t-btn {
  margin-left: var(--space-sm);
}
</style>
