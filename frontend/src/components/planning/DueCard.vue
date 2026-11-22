<template>
  <section
    v-if="items.length || gone"
    class="t-panel"
    data-tone="warn"
    aria-labelledby="due-card-title"
    data-testid="due-card"
  >
    <header class="t-panel__head">
      <h2 id="due-card-title" class="t-panel__title">Due now</h2>
    </header>
    <div class="t-panel__body">
      <p class="t-text">
        <strong>{{ SCHEDULES_STATEMENT }}</strong> Start runs the job now, with the same checks and refusals
        as any other start.
      </p>
      <p
        v-if="gone"
        class="t-alert"
        data-tone="unknown"
        data-testid="due-gone"
      >
        The reminder you opened is no longer open: {{ DUE_STATUS_WORDS[gone.status] ?? gone.status }}.
        {{ gone.note }}
      </p>
      <p
        v-if="store.error"
        class="t-alert"
        data-tone="fault"
        role="alert"
      >
        {{ store.error }}
      </p>

      <article
        v-for="item in items"
        :id="`due-item-${item.id}`"
        :key="item.id"
        class="due-item"
        :class="{ focused: item.id === focusId }"
        tabindex="-1"
        :aria-labelledby="`due-item-title-${item.id}`"
        :data-testid="`due-item-${item.id}`"
      >
        <div class="due-head">
          <h3 :id="`due-item-title-${item.id}`" class="t-sub__title">{{ item.schedule_name }}</h3>
          <span class="tag" data-tone="warn">{{ DUE_STATUS_WORDS[item.status] }}</span>
        </div>
        <dl class="t-kv">
          <dt>Due</dt>
          <dd>{{ inZone(item.due_at_utc, item.timezone) }}, {{ relativeTo(item.due_at_utc, Date.now()) }}</dd>
          <dt>Open until</dt>
          <dd>{{ inZone(item.expires_at_utc, item.timezone) }}</dd>
          <dt>Mows</dt>
          <dd>{{ jobText(item) }}</dd>
        </dl>
        <div class="actions">
          <button
            type="button"
            class="t-btn start"
            :disabled="busy || !!startRefusal || !!missing(item)"
            :aria-describedby="whyId(item)"
            :data-testid="`due-start-${item.id}`"
            @click="$emit('start', item)"
          >
            Start
          </button>
          <button
            v-if="item.status === 'due'"
            type="button"
            class="t-btn"
            :disabled="!!pending[item.id]"
            @click="act(item, 'ack')"
          >
            Acknowledge
          </button>
          <button
            type="button"
            class="t-btn"
            data-tone="warn"
            :disabled="!!pending[item.id]"
            :data-testid="`due-card-skip-${item.id}`"
            @click="act(item, 'skip')"
          >
            Skip
          </button>
        </div>
        <p v-if="missing(item)" :id="`due-missing-${item.id}`" class="t-small t-text">{{ missing(item) }}</p>
        <p
          v-else-if="startRefusal"
          :id="`due-why-${item.id}`"
          class="t-small t-text"
          :data-testid="`due-start-why-${item.id}`"
        >
          {{ startRefusal }}
        </p>
        <p
          v-if="errors[item.id]"
          class="t-alert"
          data-tone="fault"
          role="alert"
        >
          {{ errors[item.id] }}
        </p>
      </article>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, reactive } from 'vue'
import {
  DUE_STATUS_WORDS,
  SCHEDULES_STATEMENT,
  inZone,
  relativeTo,
  useSchedulesStore,
  type DueItem,
} from '@/stores/schedules'

const props = defineProps<{
  busy: boolean
  /** Why no job can start now (the same sentence the Jobs list shows); null when nothing is in the way. */
  startRefusal: string | null
  /** The jobs with their LIVE status (what the mower runs), as the Jobs list shows them. */
  jobs: Array<{ id: string; name: string; status?: string }>
  zones: Array<{ id: string; name: string }>
  /** The reminder named in ?due=, if any. */
  focusId: string | null
}>()
defineEmits<{ start: [item: DueItem] }>()

const store = useSchedulesStore()
const items = computed(() => store.due)
const pending = reactive<Record<string, boolean>>({})
const errors = reactive<Record<string, string | null>>({})

/** The reminder in ?due= when it is no longer open (expired, skipped, answered elsewhere). */
const gone = computed(() => {
  if (!props.focusId || store.due.some((i) => i.id === props.focusId)) return null
  return store.history.find((i) => i.id === props.focusId) ?? null
})

/** Why this reminder's Start is not offered, apart from the tractor's own refusal. */
function missing(item: DueItem): string | null {
  const id = item.job.planning_job_id
  const job = id ? props.jobs.find((j) => j.id === id) : null
  if (id && !job) return `The planning job this schedule names (${id}) is no longer on the mower.`
  // Already running or paused: its own Pause, Resume (which asks first) and Stop are below.
  if (job?.status === 'running') return 'This job is already running. Use its controls in the list below.'
  if (job?.status === 'paused') return 'This job is paused. Resume it from the list below, which asks first.'
  if (!id && !item.job.zones.length) return 'This reminder names no planning job and no zones.'
  return null
}
const whyId = (item: DueItem) =>
  missing(item) ? `due-missing-${item.id}` : props.startRefusal ? `due-why-${item.id}` : undefined

function jobText(item: DueItem): string {
  const id = item.job.planning_job_id
  if (id) {
    const job = props.jobs.find((j) => j.id === id)
    return `Planning job "${job?.name || id}"`
  }
  return `Zones: ${item.job.zones.map((z) => props.zones.find((m) => m.id === z)?.name ?? z).join(', ')}`
}

async function act(item: DueItem, what: 'ack' | 'skip') {
  pending[item.id] = true
  errors[item.id] = await (what === 'ack' ? store.acknowledge(item.id) : store.skip(item.id))
  pending[item.id] = false
}
</script>

<style scoped>
.due-item {
  display: grid;
  gap: var(--space-sm);
  min-width: 0;
  padding: var(--space-md);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
}
.due-item.focused {
  border: 2px solid var(--status-warn);
}
.due-item:focus-visible {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: var(--focus-ring-offset);
}
.due-head {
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
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-sm);
}
.start:not(:disabled) {
  color: var(--status-ok);
  border-color: var(--status-ok);
}
.start:hover:not(:disabled) {
  color: var(--text-on-accent);
  background: var(--status-ok);
}
</style>
