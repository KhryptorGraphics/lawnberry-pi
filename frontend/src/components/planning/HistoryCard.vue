<template>
  <section class="t-panel" aria-labelledby="history-title" data-testid="history-card">
    <header class="t-panel__head">
      <h2 id="history-title" class="t-panel__title">Job history</h2>
      <button
        type="button"
        class="t-btn"
        :disabled="loading"
        @click="load(offset)"
      >
        Refresh
      </button>
    </header>
    <div class="t-panel__body">
      <p
        v-if="error"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="history-error"
      >
        {{ error }}
        <button type="button" class="t-btn" @click="load(offset)">Retry</button>
      </p>
      <p v-else-if="!page" class="t-muted t-text" role="status">Reading the job history…</p>

      <template v-if="page">
        <div v-if="!page.items.length && page.total === 0" class="t-text" data-testid="history-empty">
          <p class="t-text"><strong>No finished runs recorded yet.</strong> A run appears here when a mission ends.</p>
        </div>

        <table v-else class="runs" data-testid="history-table">
          <caption class="visually-hidden">Finished runs, newest first</caption>
          <thead>
            <tr>
              <th scope="col">Run</th>
              <th scope="col">Start</th>
              <th scope="col">End</th>
              <th scope="col">Duration</th>
              <th scope="col">Zones</th>
              <th scope="col">Pattern</th>
              <th scope="col">Outcome</th>
              <th scope="col">Distance</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in page.items" :key="r.id" :data-testid="`history-${r.id}`">
              <th scope="row" data-label="Run">{{ r.planning_job_name || r.mission_name || r.mission_id }}</th>
              <td data-label="Start">{{ when(r.started_at_utc) }}</td>
              <td data-label="End">{{ when(r.ended_at_utc) }}</td>
              <td data-label="Duration">{{ duration(r.duration_s) }}</td>
              <td data-label="Zones">{{ zonesText(r.zones) }}</td>
              <td data-label="Pattern">{{ r.pattern ?? r.pattern_note ?? 'not recorded' }}</td>
              <td data-label="Outcome" :data-testid="`history-outcome-${r.id}`">
                <span class="tag" :data-tone="TONE[r.outcome] ?? 'unknown'">{{ OUTCOME[r.outcome] ?? r.outcome }}</span>
                <span class="t-small">{{ progress(r) }}</span>
                <span v-if="r.reason" class="t-small">{{ missionReasonWords(r.reason) }}.</span>
                <span v-if="r.reason_detail" class="t-small t-muted">{{ r.reason_detail }}</span>
              </td>
              <td data-label="Distance">{{ r.distance_m == null ? 'not reported' : `${Math.round(r.distance_m)} m` }}</td>
            </tr>
          </tbody>
        </table>

        <nav v-if="page.total > page.limit" class="pager" aria-label="Job history pages">
          <button
            type="button"
            class="t-btn"
            :disabled="loading || offset === 0"
            data-testid="history-prev"
            @click="load(Math.max(0, offset - page.limit))"
          >
            Previous
          </button>
          <span class="t-text" data-testid="history-range">{{ rangeText }}</span>
          <button
            type="button"
            class="t-btn"
            :disabled="loading || offset + page.limit >= page.total"
            data-testid="history-next"
            @click="load(offset + page.limit)"
          >
            Next
          </button>
        </nav>
        <p v-else-if="page.total" class="t-muted t-small t-text" data-testid="history-range">{{ rangeText }}</p>

        <p class="t-muted t-small t-text" data-testid="history-recorder">{{ recorderText }}</p>
      </template>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import { missionReasonWords } from '@/utils/missionText'

// GET /history/jobs (backend/src/api/routers/history.py, scheduler/history_recorder.py).
interface Run {
  id: string
  mission_id: string
  mission_name: string | null
  planning_job_id: string | null
  planning_job_name: string | null
  /** null: no planning job was linked to the mission. */
  zones: string[] | null
  pattern: string | null
  pattern_note?: string
  started_at_utc: string
  ended_at_utc: string
  duration_s: number
  outcome: string
  reason: string | null
  reason_detail: string | null
  waypoints_total: number
  waypoints_reached: number
  completion_percentage: number
  distance_m: number | null
}
interface Page {
  items: Run[]
  total: number
  limit: number
  offset: number
  recorder?: { running: boolean; method: string; interval_s: number }
}

const props = defineProps<{ zones: Array<{ id: string; name: string }> }>()
const api = useApiService()
const LIMIT = 20

const page = ref<Page | null>(null)
const offset = ref(0)
const loading = ref(false)
const error = ref<string | null>(null)

const OUTCOME: Record<string, string> = {
  completed: 'Completed',
  aborted: 'Stopped before the end',
  failed: 'Failed',
  unknown: 'End not known',
}
const TONE: Record<string, string> = { completed: 'ok', aborted: 'warn', failed: 'fault', unknown: 'unknown' }

const STAMP = { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZoneName: 'short' } as const
const stamp = new Intl.DateTimeFormat('en-GB', STAMP)
const stampYear = new Intl.DateTimeFormat('en-GB', { ...STAMP, year: 'numeric' })
/** This browser's local time, its zone named; the year only when it is not this one. */
const when = (iso: string) => {
  const t = Date.parse(iso)
  if (!Number.isFinite(t)) return 'not recorded'
  return new Date(t).getFullYear() === new Date().getFullYear() ? stamp.format(t) : stampYear.format(t)
}
function duration(s: number): string {
  if (!Number.isFinite(s) || s < 0) return 'not recorded'
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  return h ? `${h} h ${String(m).padStart(2, '0')} min` : `${m} min ${Math.round(s % 60)} s`
}
function zonesText(zones: string[] | null): string {
  if (zones === null) return 'not recorded'
  if (!zones.length) return 'all boundary zones'
  return zones.map((z) => props.zones.find((m) => m.id === z)?.name ?? z).join(', ')
}
const progress = (r: Run) =>
  r.waypoints_total ? `${r.waypoints_reached} of ${r.waypoints_total} waypoints (${Math.round(r.completion_percentage)} %)` : 'No waypoints recorded'

const rangeText = computed(() => {
  const p = page.value!
  return `${p.offset + 1}–${p.offset + p.items.length} of ${p.total}`
})
const recorderText = computed(() => {
  const r = page.value?.recorder
  if (!r) return 'The backend did not say whether runs are being recorded.'
  return r.running
    ? `Runs are recorded by checking the mission every ${r.interval_s} s, so a run shorter than that can be missed, and an end time can be up to ${r.interval_s} s late.`
    : 'The recorder is not running, so finished runs are not being recorded.'
})

async function load(at: number) {
  loading.value = true
  error.value = null
  try {
    const { data } = await api.get<Page>(`/api/v2/history/jobs?limit=${LIMIT}&offset=${at}`)
    page.value = {
      items: Array.isArray(data?.items) ? data.items : [],
      total: Number(data?.total) || 0,
      limit: Number(data?.limit) || LIMIT,
      offset: Number(data?.offset) || 0,
      recorder: data?.recorder,
    }
    offset.value = page.value.offset
  } catch (e) {
    error.value = failureMessage(e, 'Job history not read')
  } finally {
    loading.value = false
  }
}

onMounted(() => load(0))
</script>

<style scoped>
.runs {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
.runs th,
.runs td {
  padding: var(--space-sm);
  border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.2);
  text-align: left;
  vertical-align: top;
  overflow-wrap: break-word; /* never mid-word: "anywhere" shrinks the columns to single letters */
}
.runs thead th {
  color: var(--text-muted);
  font-size: var(--text-label);
  font-weight: 700;
}
.runs td[data-label='Outcome'] {
  display: grid;
  gap: var(--space-xs);
  justify-items: start;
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
.tag[data-tone='unknown'] {
  border-style: dashed;
}
.pager {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-sm);
}
.t-alert .t-btn {
  margin-left: var(--space-sm);
}

/* A phone gets one stacked block per run, label beside value: no sideways scrolling. */
@media (max-width: 900px) {
  .runs thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
  }
  .runs,
  .runs tbody,
  .runs tr,
  .runs th,
  .runs td {
    display: block;
  }
  .runs tr {
    padding: var(--space-sm) 0;
    border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.35);
  }
  .runs th,
  .runs td {
    display: grid;
    grid-template-columns: 6.5rem minmax(0, 1fr);
    gap: var(--space-sm);
    padding: var(--space-xs) 0;
    border: 0;
  }
  .runs th[scope='row'] {
    font-weight: 700;
  }
  .runs th::before,
  .runs td::before {
    content: attr(data-label);
    color: var(--text-muted);
    font-weight: 400;
  }
  .runs td[data-label='Outcome'] {
    grid-template-columns: 6.5rem minmax(0, 1fr);
  }
  .runs td[data-label='Outcome'] > * {
    grid-column: 2;
  }
}
</style>
