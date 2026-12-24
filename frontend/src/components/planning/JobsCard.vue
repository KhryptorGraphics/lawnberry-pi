<template>
  <div class="jobs-card">
    <!-- Current & Queued Jobs -->
    <div class="card">
      <div class="card-header">
        <h3>Current &amp; Queued Jobs</h3>
        <button class="btn btn-sm btn-secondary" @click="$emit('refresh')">
          Refresh
        </button>
      </div>
      <div class="card-body">
        <p
          v-if="stateNote"
          class="note"
          role="status"
          data-testid="jobs-state-note"
        >
          {{ stateNote }}
        </p>
        <p v-if="!loaded && !error" class="empty-state" role="status">Loading jobs from the mower…</p>
        <div
          v-else-if="error"
          class="note note--fault"
          role="alert"
          data-testid="jobs-error"
        >
          {{ error }}
        </div>
        <div v-else-if="jobs.length === 0" class="empty-state" data-testid="jobs-empty">
          <p>The mower holds no jobs.</p>
          <p class="reason">Start one from the Zones tab, or use Quick Mow. Jobs are kept in the backend's data folder.</p>
        </div>

        <div v-if="jobs.length" class="jobs-list">
          <div
            v-for="job in jobs"
            :key="job.id"
            class="job-item"
            :class="`status-${job.status ?? 'scheduled'}`"
            :data-testid="`job-${job.id}`"
          >
            <div class="job-header">
              <div class="job-title">
                <h4>{{ job.name }}</h4>
                <span class="status-badge" :class="`status-${job.status ?? 'scheduled'}`">
                  {{ formatJobStatus(job.status) }}
                </span>
              </div>
              <div class="job-actions">
                <button
                  v-if="canStart(job)"
                  class="btn btn-xs btn-success"
                  :disabled="busy || !!startRefusal"
                  :aria-describedby="startRefusal ? 'jobs-start-why' : undefined"
                  @click="$emit('start', job)"
                >
                  Start
                </button>
                <button
                  v-if="job.status === 'running'"
                  class="btn btn-xs btn-warning"
                  :disabled="busy"
                  @click="$emit('pause', job)"
                >
                  Pause
                </button>
                <button
                  v-if="job.status === 'paused'"
                  class="btn btn-xs btn-success"
                  :disabled="busy || !!resumeRefusal"
                  :aria-describedby="resumeRefusal ? 'jobs-resume-why' : undefined"
                  :aria-label="RESUME_BUTTON_ARIA"
                  @click="$emit('resume', job)"
                >
                  {{ RESUME_BUTTON_LABEL }}
                </button>
                <button
                  v-if="job.status === 'running' || job.status === 'paused'"
                  class="btn btn-xs btn-danger"
                  :disabled="busy"
                  @click="$emit('stop', job)"
                >
                  Stop job
                </button>
                <button
                  v-else
                  class="btn btn-xs btn-secondary"
                  :disabled="busy"
                  @click="$emit('delete', job)"
                >
                  Delete
                </button>
              </div>
            </div>

            <div class="job-details">
              <div class="job-info">
                <span>Zones: {{ job.zones.length ? job.zones.join(', ') : 'all boundary zones' }}</span>
                <span v-if="job.scheduled_start">Start: {{ formatDateTime(job.scheduled_start) }}</span>
              </div>

              <p v-if="job.status === 'paused'" class="note" :data-testid="`job-${job.id}-paused`">
                <template v-if="estopLatched === true"><strong>Paused by E-stop.</strong> The E-stop is latched. </template>
                <template v-else><strong>Paused.</strong> </template>
                The backend does not record why a job paused. {{ RESUME_NOTE }}
              </p>

              <p
                v-if="job.hold"
                class="note"
                :class="{ 'note--fault': job.hold.cause === 'sensor' }"
                :role="job.hold.cause === 'sensor' ? 'alert' : 'status'"
                :data-testid="`job-${job.id}-hold`"
              >
                <strong>{{ HOLD_TITLE }}</strong> {{ holdText(job.hold) }}
              </p>

              <div v-if="job.status === 'running'" class="job-progress">
                <div class="progress-bar">
                  <div class="progress-fill" :style="{ transform: `scaleX(${(job.progress ?? 0) / 100})` }" />
                </div>
                <span class="progress-text">{{ job.progress ?? 0 }}% complete</span>
                <span v-if="job.estimated_remaining" class="time-remaining">
                  ~{{ job.estimated_remaining }} min remaining
                </span>
              </div>
            </div>
          </div>
        </div>
        <p
          v-if="startRefusal && jobs.some(canStart)"
          id="jobs-start-why"
          class="reason"
          data-testid="jobs-start-why"
        >
          {{ startRefusal }}
        </p>
        <p v-if="resumeRefusal && jobs.some((j) => j.status === 'paused')" id="jobs-resume-why" class="reason">{{ resumeRefusal }}</p>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import type { ObstacleHold } from '@/types/control'
import {
  HOLD_TITLE,
  holdText,
  RESUME_BUTTON_ARIA,
  RESUME_BUTTON_LABEL,
  RESUME_NOTE,
} from '@/utils/missionText'

// Presentational card for the "Current Jobs" tab. All state/logic lives in
// PlanningView.vue; this renders props and emits lifecycle actions up.
interface MowJob {
  id: string
  name: string
  zones: string[]
  /** 'idle': the job record says running or paused but the mower holds no such mission. */
  status?: 'scheduled' | 'running' | 'paused' | 'completed' | 'cancelled' | 'failed' | 'idle'
  scheduled_start?: string
  progress?: number
  estimated_remaining?: number | null
  /** Set while the job runs and the obstacle stop keeps the mower standing. */
  hold?: ObstacleHold | null
}

defineProps<{
  jobs: MowJob[]
  busy: boolean
  /** The first read of the job list has finished (successfully or not). */
  loaded: boolean
  error: string | null
  /** Something about the live state could not be read; the status shown may be the stored one. */
  stateNote: string | null
  /** Why a job cannot be started now, in the backend's words. null: nothing in the way. */
  startRefusal: string | null
  resumeRefusal: string | null
  estopLatched: boolean | null
  formatJobStatus: (status: string | undefined) => string
  formatDateTime: (dateString: string) => string
}>()

defineEmits<{
  refresh: []
  start: [job: MowJob]
  pause: [job: MowJob]
  resume: [job: MowJob]
  /** Running or paused: stops the mower's run (POST .../cancel). */
  stop: [job: MowJob]
  /** Not running: removes the record (DELETE). Never stops a run. */
  delete: [job: MowJob]
}>()

// The backend gives a new job no status at all; "scheduled" is what that means.
// A cancelled or failed job can be started again.
const canStart = (job: MowJob) =>
  !job.status || ['scheduled', 'idle', 'cancelled', 'failed'].includes(job.status)
</script>

<style scoped>
/*
 * Shared card-shell/button primitives are duplicated here from
 * PlanningView.vue — Vue's scoped CSS only stamps the parent's scope-id onto
 * a child component's ROOT element, so nested elements need their own copy of
 * these rules to render identically. Keep in sync with PlanningView.vue (and
 * sibling planning cards) if any of these change.
 */
.card {
  background: var(--secondary-dark);
  border: 1px solid var(--primary-light);
  border-radius: 8px;
  margin-bottom: 1rem;
}

.card-header {
  background: var(--primary-dark);
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--primary-light);
  border-radius: 8px 8px 0 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.card-header h3 {
  margin: 0;
  color: var(--accent-green);
  font-size: 1.25rem;
}

.card-body {
  padding: 1.5rem;
}

.empty-state {
  text-align: center;
  padding: 1.5rem 0.5rem;
  color: var(--text-muted);
}

.btn {
  padding: 0.75rem 1.5rem;
  border: none;
  border-radius: 4px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.3s ease;
}

.btn-primary {
  background: var(--accent-green);
  color: var(--primary-dark);
}

.btn-secondary {
  background: var(--primary-light);
  color: var(--text-color);
}

.btn-success {
  background: var(--accent-green);
  color: var(--primary-dark);
}

.btn-warning {
  background: var(--warning);
  color: var(--text-on-accent);
}

.btn-danger {
  background: var(--danger);
  color: var(--text-on-accent);
}

.btn:hover:not(:disabled) {
  transform: translateY(-2px);
}

.btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.btn-sm {
  padding: 0.5rem 1rem;
  font-size: 0.875rem;
}

.btn-xs {
  padding: 0.25rem 0.5rem;
  font-size: 0.75rem;
  min-height: 44px;
  min-width: 44px;
}

/* Jobs-card-specific rules (moved verbatim from PlanningView.vue). */
.jobs-list {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.job-item {
  background: var(--primary-dark);
  border: 1px solid var(--primary-light);
  border-radius: 8px;
  padding: 1rem;
  transition: all 0.3s ease;
}

.job-item:hover {
  border-color: var(--accent-green);
}

.job-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 1rem;
}

.job-title {
  flex: 1;
}

.job-title h4 {
  margin: 0 0 0.5rem 0;
  color: var(--text-color);
}

.status-badge {
  padding: 0.25rem 0.75rem;
  border-radius: 4px;
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
}

.status-scheduled {
  background: rgb(var(--teal-rgb) / 0.2);
  color: var(--info);
  border: 1px solid var(--info);
}

.status-running {
  background: rgb(var(--mint-rgb) / 0.2);
  color: var(--accent-green);
  border: 1px solid var(--accent-green);
}

.status-paused {
  background: rgb(var(--amber-rgb) / 0.2);
  color: var(--warning);
  border: 1px solid var(--warning);
}

.status-idle {
  background: var(--surface-2);
  color: var(--text-muted);
  border: 1px solid var(--border-strong);
}

.status-completed {
  background: rgb(var(--mint-rgb) / 0.2);
  color: var(--accent-green);
  border: 1px solid var(--accent-green);
}

.job-actions {
  display: flex;
  gap: 0.5rem;
  flex-wrap: wrap;
}

.job-details {
  color: var(--text-muted);
  font-size: 0.875rem;
}

.job-info {
  display: flex;
  gap: 1rem;
  flex-wrap: wrap;
  margin-bottom: 1rem;
}

.job-progress {
  margin-top: 1rem;
}

.progress-bar {
  width: 100%;
  height: 8px;
  background: var(--primary-light);
  border-radius: 4px;
  overflow: hidden;
  margin-bottom: 0.5rem;
}

.progress-fill {
  height: 100%;
  width: 100%;
  transform-origin: left;
  background: var(--accent-green);
  transition: transform 0.3s ease;
}

.progress-text, .time-remaining {
  font-size: 0.875rem;
  color: var(--text-muted);
  margin-right: 1rem;
}

.note {
  margin: 0.75rem 0 0;
  padding: 0.5rem 0.75rem;
  border: 1px solid var(--warning);
  border-radius: 4px;
  background: rgb(var(--amber-rgb) / 0.12);
  color: var(--text);
  font-size: 0.875rem;
  overflow-wrap: anywhere;
}
.note--fault { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.12); }
.reason { margin: 0.5rem 0 0; color: var(--text-muted); font-size: 0.875rem; }

@media (max-width: 768px) {
  .job-header {
    flex-direction: column;
    gap: 1rem;
    align-items: stretch;
  }

  .job-actions .btn { flex: 1 1 auto; }

  .job-info {
    flex-direction: column;
    gap: 0.5rem;
  }
}
</style>
