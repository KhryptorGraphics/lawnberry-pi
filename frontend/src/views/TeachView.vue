<template>
  <div class="teach">
    <header class="teach__head">
      <h1>Teach</h1>
      <p class="t-text">
        Drive the mower by hand along a boundary or a path; the mower records where it has been. Recording only
        listens: it never moves the mower, and saving starts nothing.
      </p>
    </header>

    <NotAvailable
      v-if="status?.simulated"
      kind="simulated"
      what="Positions"
      reason="SIM_MODE is on: the recorded positions come from the simulator, not from the receiver. Nothing saved here describes the real lawn."
      data-testid="teach-sim"
    />
    <p v-if="store.statusError" class="t-alert" data-tone="fault" role="alert" data-testid="teach-status-error">
      <span class="t-alert__lead">{{ store.statusError }}</span>
      <template v-if="status"> The numbers below are the last ones read and may be old.</template>
      <button type="button" class="t-btn teach__retry" @click="store.refresh()">Retry</button>
    </p>
    <p v-if="status?.resumed_after_restart && store.active" class="t-alert" data-tone="warn" role="alert" data-testid="teach-restarted">
      <span class="t-alert__lead">The backend restarted during this recording.</span>
      It is paused and the points recorded before the restart are kept. Press Resume to carry on from where the
      mower is now.
    </p>

    <!-- Quality warning: says so the moment points stop being recorded. -->
    <p v-if="qualityAlert" class="t-alert teach__quality" :data-tone="qualityAlert.tone" role="alert" data-testid="teach-quality-warning">
      <span class="t-alert__lead">{{ qualityAlert.lead }}</span> {{ qualityAlert.text }}
    </p>

    <div class="teach__grid">
      <TeachMap
        ref="mapRef"
        class="teach__map"
        :track="store.track"
        :review-geometry="phase === 'stopped' ? (review?.geometry ?? []) : []"
        :closed="isRing"
        :closing-segment="phase === 'stopped' && closeRing ? (review?.closing_segment ?? null) : null"
        :problem-points="problemPoints"
        :follow="phase === 'recording'"
      />

      <div class="teach__side">
        <!-- Fix quality: shown in every state, so the operator knows before starting. -->
        <section class="t-panel" aria-labelledby="teach-fix-title" data-testid="teach-fix">
          <header class="t-panel__head">
            <h2 id="teach-fix-title" class="t-panel__title">Fix quality</h2>
            <StatusBadge v-if="status" :tone="fixBadge.tone" :text="fixBadge.text" prefix="Fix" />
          </header>
          <div class="t-panel__body">
            <p v-if="!status && !store.statusError" class="t-muted t-text" role="status">Reading the recorder…</p>
            <template v-else-if="status">
              <NotAvailable
                v-if="status.fix.quality === 'none' || status.fix.quality === 'rejected'"
                compact
                kind="not-available"
                what="A position good enough to record"
                :reason="status.fix.detail"
                :action="fixAction"
                data-testid="teach-fix-na"
              />
              <p v-else class="t-text" data-testid="teach-fix-detail">{{ status.fix.detail }}</p>
              <dl class="t-kv">
                <dt>RTK</dt>
                <dd data-testid="teach-fix-rtk">{{ status.fix.rtk_status ?? 'not reported' }}</dd>
                <dt>Accuracy</dt>
                <dd data-testid="teach-fix-accuracy">
                  {{ status.fix.accuracy_m === null ? 'not reported' : `±${status.fix.accuracy_m.toFixed(3)} m` }}
                  <span class="t-muted">(limit {{ status.settings.max_accuracy_m.toFixed(2) }} m)</span>
                </dd>
                <dt>Age</dt>
                <dd>{{ status.fix.age_s === null ? 'not reported' : `${status.fix.age_s.toFixed(1)} s` }}</dd>
              </dl>
            </template>
          </div>
        </section>

        <!-- Step 1: what to record -->
        <section v-if="phase === 'idle'" class="t-panel" aria-labelledby="teach-start-title" data-testid="teach-start">
          <header class="t-panel__head"><h2 id="teach-start-title" class="t-panel__title">New recording</h2></header>
          <form class="t-panel__body teach__form" @submit.prevent="start">
            <fieldset class="teach__kinds">
              <legend>What are you driving?</legend>
              <label v-for="k in KINDS" :key="k" class="teach__kind" :class="{ 'teach__kind--on': form.kind === k }">
                <input v-model="form.kind" type="radio" name="teach-kind" :value="k" :data-testid="`teach-kind-${k}`">
                <span>{{ KIND_WORDS[k].label }}</span>
              </label>
            </fieldset>
            <p class="t-text" data-testid="teach-kind-hint">{{ KIND_WORDS[form.kind].hint }}</p>
            <div class="teach__field">
              <label for="teach-name">Name</label>
              <input
                id="teach-name"
                v-model.trim="form.name"
                type="text"
                maxlength="80"
                autocomplete="off"
                :aria-invalid="nameMissing && touched"
                aria-describedby="teach-name-help"
                data-testid="teach-name"
                @blur="touched = true"
              >
              <p id="teach-name-help" class="t-small" :class="nameMissing && touched ? 'teach__error' : 't-muted'">
                {{ nameMissing && touched ? 'Give the recording a name, for example "Back lawn".' : 'Shown on the map or in the job list after saving.' }}
              </p>
            </div>
            <div class="teach__field">
              <label for="teach-accuracy">Accuracy limit (m)</label>
              <input
                id="teach-accuracy"
                v-model.number="form.max_accuracy_m"
                type="number"
                inputmode="decimal"
                min="0.01"
                max="1"
                step="0.01"
                :aria-invalid="accuracyBad"
                aria-describedby="teach-accuracy-help"
                data-testid="teach-accuracy"
              >
              <p id="teach-accuracy-help" class="t-small" :class="accuracyBad ? 'teach__error' : 't-muted'">
                {{ accuracyBad ? 'Enter a limit from 0.01 to 1 m.' : 'A position worse than this is not recorded. 0.05 m needs RTK fixed; the simulator reports about 0.6 m.' }}
              </p>
            </div>
            <label class="teach__check">
              <input v-model="form.allow_float" type="checkbox" data-testid="teach-allow-float">
              <span>Also record RTK float points</span>
            </label>
            <p v-if="form.allow_float" class="t-alert" data-tone="warn" data-testid="teach-float-note">
              <span class="t-alert__lead">Float points can be tens of centimetres off.</span>
              They are recorded, flagged and drawn dotted; check them in the review before saving.
            </p>
          </form>
        </section>

        <!-- Step 2: recording -->
        <section v-else-if="store.active && status" class="t-panel" :data-tone="phase === 'paused' ? 'warn' : undefined" aria-labelledby="teach-rec-title" data-testid="teach-recording">
          <header class="t-panel__head">
            <h2 id="teach-rec-title" class="t-panel__title">
              <span class="teach__dot" :class="{ 'teach__dot--live': phase === 'recording' }" aria-hidden="true" />
              {{ phase === 'recording' ? 'Recording' : 'Paused' }}: {{ status.name }}
            </h2>
            <StatusBadge :tone="phase === 'recording' ? 'ok' : 'warn'" :text="phase === 'recording' ? 'Recording' : 'Paused'" prefix="Recorder" />
          </header>
          <div class="t-panel__body">
            <p class="t-text">{{ KIND_WORDS[status.kind ?? 'path'].hint }}</p>
            <dl class="teach__counts">
              <div><dt>Points</dt><dd data-testid="teach-points">{{ status.points }}</dd></div>
              <div><dt>Distance</dt><dd data-testid="teach-distance">{{ status.distance_m.toFixed(1) }} m</dd></div>
              <div><dt>Not recorded</dt><dd data-testid="teach-rejected">{{ status.rejected.total }}</dd></div>
            </dl>
            <p v-if="status.float_points" class="t-text" data-testid="teach-float-count">
              {{ status.float_points }} of the points are RTK float (flagged).
            </p>
            <template v-if="status.rejected.total">
              <h3 class="t-sub__title">Why positions were not recorded</h3>
              <ul class="t-list" data-testid="teach-reasons">
                <li v-for="r in reasons" :key="r.code">{{ r.count }} × {{ r.words }}</li>
              </ul>
              <p v-if="status.last_rejection" class="t-muted t-small" data-testid="teach-last-rejection">
                Last: {{ status.last_rejection.detail }}
              </p>
            </template>
            <p class="t-muted t-small">
              A point is kept every {{ status.settings.min_spacing_m.toFixed(2) }} m; closer readings are passed over
              ({{ status.skipped_close }} so far).
            </p>
          </div>
        </section>

        <!-- Step 3: review -->
        <section v-else-if="phase === 'stopped' && status" class="t-panel" aria-labelledby="teach-review-title" data-testid="teach-review">
          <header class="t-panel__head">
            <h2 id="teach-review-title" class="t-panel__title">Review: {{ status.name }}</h2>
            <StatusBadge v-if="review" :tone="review.can_save ? 'ok' : 'fault'" :text="review.can_save ? 'Can be saved' : 'Cannot be saved'" prefix="Review" />
          </header>
          <div class="t-panel__body">
            <p v-if="store.reviewError" class="t-alert" data-tone="fault" role="alert" data-testid="teach-review-error">
              <span class="t-alert__lead">{{ store.reviewError }}</span>
              <button type="button" class="t-btn teach__retry" @click="runReview">Retry</button>
            </p>
            <p v-else-if="!review" class="t-muted t-text" role="status">Working out the shape…</p>

            <div class="teach__field">
              <label for="teach-tolerance">Simplify: {{ tolerance.toFixed(2) }} m</label>
              <input
                id="teach-tolerance"
                v-model.number="tolerance"
                type="range"
                min="0"
                max="1"
                step="0.05"
                aria-describedby="teach-tolerance-help"
                :aria-valuetext="`${tolerance.toFixed(2)} metres`"
                data-testid="teach-tolerance"
              >
              <p id="teach-tolerance-help" class="t-muted t-small">
                Points closer to the line than this are dropped. The map shows the result as you move it.
              </p>
            </div>

            <template v-if="review">
              <dl class="t-kv" data-testid="teach-review-facts">
                <dt>Points</dt>
                <dd data-testid="teach-review-points">
                  {{ review.points }} kept of {{ review.raw_points }}<template v-if="review.outliers_removed">, {{ review.outliers_removed }} outlier{{ review.outliers_removed === 1 ? '' : 's' }} removed</template>
                </dd>
                <template v-if="review.area_m2 !== null">
                  <dt>Area</dt>
                  <dd data-testid="teach-review-area">{{ review.area_m2.toFixed(0) }} m²</dd>
                </template>
                <template v-if="review.perimeter_m !== null">
                  <dt>Perimeter</dt>
                  <dd data-testid="teach-review-perimeter">{{ review.perimeter_m.toFixed(1) }} m</dd>
                </template>
                <template v-if="review.length_m !== null">
                  <dt>Length</dt>
                  <dd data-testid="teach-review-length">{{ review.length_m.toFixed(1) }} m</dd>
                </template>
                <template v-if="review.closing_gap_m !== null">
                  <dt>Gap to the start</dt>
                  <dd data-testid="teach-review-gap">{{ review.closing_gap_m.toFixed(2) }} m</dd>
                </template>
              </dl>
              <label v-if="isRing && review.closing_segment" class="teach__check">
                <input v-model="closeRing" type="checkbox" data-testid="teach-close">
                <span>Close it with a straight line of {{ (review.closing_gap_m ?? 0).toFixed(2) }} m (drawn dashed)</span>
              </label>

              <h3 id="teach-problems-title" class="t-sub__title" tabindex="-1">Problems</h3>
              <p v-if="!problems.length" class="t-text" data-testid="teach-no-problems">None found.</p>
              <ul v-else class="teach__problems" data-testid="teach-problems">
                <li v-for="(p, i) in problems" :key="`${p.code}-${i}`" class="t-alert" :data-tone="p.blocking ? 'fault' : 'warn'" :data-testid="`teach-problem-${p.code}`">
                  <span class="t-alert__lead">{{ p.blocking ? 'Must be fixed' : 'Check' }}:</span> {{ p.message }}
                  <button v-if="p.where" type="button" class="t-btn teach__retry" @click="mapRef?.focus(p.where)">Show on the map</button>
                </li>
              </ul>
              <p v-if="!review.can_save" class="t-text" data-testid="teach-cannot-save">
                This recording cannot be saved as it is. Discard it and drive it again, or change the simplification.
              </p>
            </template>

            <div class="teach__field">
              <label for="teach-save-name">Save as</label>
              <input id="teach-save-name" v-model.trim="saveName" type="text" maxlength="80" autocomplete="off" data-testid="teach-save-name">
            </div>
          </div>
        </section>

        <p v-if="store.actionError" class="t-alert" data-tone="fault" role="alert" data-testid="teach-action-error">
          <span class="t-alert__lead">{{ store.actionError }}</span>
        </p>

        <section v-if="store.saved" class="t-alert" data-tone="ok" role="status" data-testid="teach-saved">
          <p><span class="t-alert__lead">Saved "{{ store.saved.name }}" as {{ store.saved.type === 'zone' ? 'a zone on the map' : 'a planning job' }}.</span> Nothing was started.</p>
          <p>
            <router-link v-if="store.saved.type === 'zone'" to="/maps" class="teach__link">Open Maps to see it</router-link>
            <router-link v-else to="/planning" class="teach__link">Open Planning to see the job</router-link>
          </p>
          <NotAvailable
            v-if="store.saved.type === 'job'"
            compact
            kind="not-available"
            what="Running a taught path from Planning"
            reason="The job holds the path's waypoints, but the Start button in Planning does not run a taught path yet: the mower answers that the start is rejected, and nothing moves."
            action="Keep the recording. The backend's job start has to pass the waypoints to the mission before a taught path can be driven."
            data-testid="teach-path-not-runnable"
          />
        </section>
      </div>
    </div>

    <!-- The one-handed bar: the next action for this step, above the E-stop dock, never over it. -->
    <div class="teach__bar" data-testid="teach-bar">
      <template v-if="phase === 'idle'">
        <button type="button" class="t-btn teach__go" :disabled="!!store.busy" data-testid="teach-start-btn" @click="start">
          {{ store.busy === 'start' ? 'Starting…' : 'Start recording' }}
        </button>
      </template>
      <template v-else-if="store.active">
        <button v-if="phase === 'recording'" type="button" class="t-btn teach__go" data-tone="warn" :disabled="!!store.busy" data-testid="teach-pause" @click="store.command('pause')">
          {{ store.busy === 'pause' ? 'Pausing…' : 'Pause' }}
        </button>
        <button v-else type="button" class="t-btn teach__go" :disabled="!!store.busy" data-testid="teach-resume" @click="store.command('resume')">
          {{ store.busy === 'resume' ? 'Resuming…' : 'Resume' }}
        </button>
        <button type="button" class="t-btn teach__go" :disabled="!!store.busy" data-testid="teach-stop" @click="stop">
          {{ store.busy === 'stop' ? 'Stopping…' : 'Stop and review' }}
        </button>
      </template>
      <template v-else-if="phase === 'stopped'">
        <button type="button" class="t-btn teach__go teach__go--save" :disabled="!!store.busy || !review?.can_save" :aria-describedby="review && !review.can_save ? 'teach-save-why' : undefined" data-testid="teach-save" @click="save">
          {{ store.busy === 'save' ? 'Saving…' : 'Save' }}
        </button>
        <button type="button" class="t-btn teach__go teach__go--danger" :disabled="!!store.busy" data-testid="teach-discard" @click="discard">
          {{ store.busy === 'discard' ? 'Discarding…' : 'Discard' }}
        </button>
        <p v-if="review && !review.can_save" id="teach-save-why" class="teach__bar-note">
          Save is locked.
          <button type="button" class="teach__link teach__link--button" @click="showProblems">Show the problems</button>
        </p>
      </template>
    </div>

    <section class="t-panel teach__list" aria-labelledby="teach-list-title" data-testid="teach-recordings">
      <header class="t-panel__head"><h2 id="teach-list-title" class="t-panel__title">Recordings</h2></header>
      <div class="t-panel__body">
        <p v-if="store.listError" class="t-alert" data-tone="fault" role="alert">
          <span class="t-alert__lead">{{ store.listError }}</span>
          <button type="button" class="t-btn teach__retry" @click="store.loadRecordings()">Retry</button>
        </p>
        <p v-else-if="!store.recordings.length" class="t-muted t-text" data-testid="teach-no-recordings">
          No recordings yet. Start one above, then drive the mower by hand.
        </p>
        <ul v-else class="teach__rows">
          <li v-for="r in store.recordings" :key="r.id" class="teach__row" :data-testid="`teach-row-${r.id}`">
            <div class="teach__row-text">
              <strong>{{ r.name }}</strong>
              <span class="t-muted">
                {{ KIND_WORDS[r.kind]?.label ?? r.kind }}, {{ r.points }} points, {{ r.distance_m.toFixed(1) }} m,
                {{ r.state === 'saved' && r.saved ? `saved as ${r.saved.type === 'zone' ? 'a zone' : 'a job'}` : r.state }}
              </span>
            </div>
            <button v-if="r.id !== status?.recording_id" type="button" class="t-btn" :aria-label="`Delete the recording ${r.name}`" :disabled="!!store.busy" @click="remove(r.id, r.name)">
              Delete
            </button>
          </li>
        </ul>
      </div>
    </section>

    <p class="sr-only" role="status" aria-live="polite" data-testid="teach-announce">{{ announce }}</p>
  </div>
</template>

<script setup lang="ts">
// Teach-and-repeat. The operator drives the mower by hand; this page starts and stops the
// RECORDER, shows the trace and the fix quality, and saves the result as a zone or a job.
// It has no control that moves the mower, and nothing here starts a job or a mission.
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useTeachStore } from '@/stores/teach'
import { useMapStore } from '@/stores/map'
import { useConfirmStore } from '@/stores/confirm'
import NotAvailable from '@/components/ui/NotAvailable.vue'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import TeachMap from '@/components/teach/TeachMap.vue'
import { KIND_WORDS, REJECT_WORDS, type TeachKind } from '@/types/teach'
import type { Tone } from '@/utils/controllerView'

const store = useTeachStore()
const mapStore = useMapStore()
const confirm = useConfirmStore()
const mapRef = ref<InstanceType<typeof TeachMap> | null>(null)

const KINDS: TeachKind[] = ['boundary', 'exclusion', 'path']
const form = reactive<{ kind: TeachKind; name: string; allow_float: boolean; max_accuracy_m: number }>({
  kind: 'boundary',
  name: '',
  allow_float: false,
  max_accuracy_m: 0.05,
})
const accuracyBad = computed(() => !(typeof form.max_accuracy_m === 'number' && form.max_accuracy_m >= 0.01 && form.max_accuracy_m <= 1))
const touched = ref(false)
const nameMissing = computed(() => !form.name)

const status = computed(() => store.status)
const review = computed(() => store.review)
const phase = computed(() => store.state)
const isRing = computed(() => status.value?.kind === 'boundary' || status.value?.kind === 'exclusion')

const fixBadge = computed<{ tone: Tone; text: string }>(() => {
  const q = status.value?.fix.quality
  if (q === 'ok') return { tone: 'ok', text: 'Good: recorded' }
  if (q === 'float') return { tone: 'warn', text: 'Float: flagged' }
  if (q === 'rejected') return { tone: 'fault', text: 'Not recorded' }
  return { tone: 'unknown', text: 'No position' }
})
const fixAction = computed(() =>
  status.value?.fix.quality === 'none'
    ? 'Check that the GPS receiver is connected and has a view of the sky.'
    : 'Wait for RTK fixed: check the base station and the corrections link, and keep the antenna clear of trees and walls.'
)

// Shown as an alert while a recording is running and points are not being kept as asked.
const qualityAlert = computed<{ tone: Tone; lead: string; text: string } | null>(() => {
  const s = status.value
  if (!s || phase.value !== 'recording') return null
  // A point that could not be written to disk is a loss, not a quality matter: say so first.
  if (s.last_rejection?.reason === 'storage') {
    return { tone: 'fault', lead: 'A point could not be saved on the mower.', text: s.last_rejection.detail }
  }
  if (s.fix.quality === 'rejected' || s.fix.quality === 'none') {
    return { tone: 'fault', lead: 'Points are not being recorded.', text: s.warning ?? s.fix.detail }
  }
  if (s.fix.quality === 'float') {
    return { tone: 'warn', lead: 'RTK float: these points are less accurate.', text: s.warning ?? s.fix.detail }
  }
  return s.warning ? { tone: 'warn', lead: 'Check:', text: s.warning } : null
})

const reasons = computed(() =>
  Object.entries(status.value?.rejected.reasons ?? {})
    .filter(([, count]) => count > 0)
    .map(([code, count]) => ({ code, count, words: REJECT_WORDS[code] ?? code.replace(/_/g, ' ') }))
)

// --- review ---------------------------------------------------------------------------------
const tolerance = ref(0.1)
const closeRing = ref(true)
const saveName = ref('')
let debounce: ReturnType<typeof setTimeout> | null = null

function runReview() {
  const id = status.value?.recording_id
  if (id && phase.value === 'stopped') void store.loadReview(id, tolerance.value, closeRing.value)
}
watch(
  () => [phase.value, status.value?.recording_id] as const,
  ([p]) => {
    if (p !== 'stopped') return
    saveName.value = status.value?.name ?? ''
    runReview()
  },
  { immediate: true }
)
watch([tolerance, closeRing], () => {
  if (debounce) clearTimeout(debounce)
  debounce = setTimeout(runReview, 250)
})

// The review's problems, then any a refused save added that the review did not already list.
const problems = computed(() => {
  const listed = review.value?.problems ?? []
  const extra = store.saveProblems.filter((p) => !listed.some((l) => l.code === p.code && l.message === p.message))
  return [...listed.filter((p) => p.blocking), ...extra, ...listed.filter((p) => !p.blocking)]
})
const problemPoints = computed<Array<[number, number]>>(() =>
  phase.value === 'stopped' ? problems.value.flatMap((p) => (p.where ? [p.where] : [])) : []
)

// --- actions: each goes to the recorder only --------------------------------------------------
function showProblems() {
  const title = document.getElementById('teach-problems-title')
  title?.scrollIntoView({ block: 'center' })
  title?.focus({ preventScroll: true })
}
async function start() {
  touched.value = true
  if (nameMissing.value) {
    document.getElementById('teach-name')?.focus()
    return
  }
  if (accuracyBad.value) {
    document.getElementById('teach-accuracy')?.focus()
    return
  }
  await store.command('start', {
    kind: form.kind,
    name: form.name,
    allow_float: form.allow_float,
    max_accuracy_m: form.max_accuracy_m,
  })
}
async function stop() {
  const ok = await confirm.ask({
    title: 'Stop recording?',
    message: 'The recording ends here and goes to review. You cannot add to it afterwards.',
    confirmLabel: 'Stop and review',
    cancelLabel: 'Keep recording',
  })
  if (ok) await store.command('stop')
}
async function save() {
  const s = status.value
  if (!s?.recording_id || !review.value?.can_save) return
  const ok = await confirm.ask({
    title: `Save "${saveName.value || s.name}"?`,
    message: `It is saved as ${KIND_WORDS[s.kind ?? 'path'].saved}. Saving starts nothing: the mower does not move.${s.kind === 'path' ? ' Planning cannot run a taught path yet.' : ''}`,
    confirmLabel: 'Save',
    cancelLabel: 'Not yet',
  })
  if (!ok) return
  if (await store.save(s.recording_id, tolerance.value, closeRing.value, saveName.value || null)) {
    // The saved zone is on the map now: read it again so the trace sits on the new picture.
    void mapStore.loadConfiguration('default').catch(() => undefined)
  }
}
async function discard() {
  const ok = await confirm.ask({
    title: 'Discard this recording?',
    message: `"${status.value?.name ?? 'This recording'}" and its ${status.value?.points ?? 0} points are deleted. This cannot be undone.`,
    confirmLabel: 'Discard',
    cancelLabel: 'Keep it',
    danger: true,
  })
  if (ok) await store.command('discard')
}
async function remove(id: string, name: string) {
  const ok = await confirm.ask({
    title: 'Delete this recording?',
    message: `"${name}" is deleted from the recordings list. A zone or job already saved from it stays.`,
    confirmLabel: 'Delete',
    cancelLabel: 'Keep it',
    danger: true,
  })
  if (ok) await store.remove(id)
}

// --- announcements: state changes only, never every point --------------------------------------
const announce = ref('')
watch(phase, (now, before) => {
  if (before === undefined || now === before) return
  const name = status.value?.name ?? ''
  announce.value =
    now === 'recording'
      ? `Recording ${name}.`
      : now === 'paused'
        ? `Recording paused at ${status.value?.points ?? 0} points.`
        : now === 'stopped'
          ? `Recording stopped with ${status.value?.points ?? 0} points. Review it, then save or discard.`
          : store.saved
            ? `Saved ${store.saved.name}. Nothing was started.`
            : 'No recording in progress.'
})

onMounted(() => {
  void store.start()
  if (!mapStore.configuration) void mapStore.loadConfiguration('default').catch(() => undefined)
})
onBeforeUnmount(() => {
  store.stop()
  if (debounce) clearTimeout(debounce)
})
</script>

<style scoped>
.teach {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
  font-family: var(--font-sans);
  color: var(--text);
}
.teach__head h1 {
  margin: 0 0 var(--space-xs);
  font-family: var(--font-display);
  font-size: 1.5rem;
  letter-spacing: var(--tracking-label);
  text-transform: uppercase;
  color: var(--signal-cyan);
}
.teach__head p {
  margin: 0;
  max-width: 70ch;
}
.teach__grid {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
}
.teach__side {
  display: grid;
  align-content: start;
  gap: var(--space-md);
  min-width: 0;
}
@media (min-width: 1024px) {
  .teach__grid {
    grid-template-columns: minmax(0, 3fr) minmax(320px, 2fr);
    align-items: start;
  }
  .teach__map {
    position: sticky;
    top: var(--space-md);
    height: min(70vh, 720px);
  }
}
.teach__retry {
  margin-inline-start: var(--space-sm);
}
.teach__form {
  display: grid;
  gap: var(--space-sm);
}
.teach__kinds {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--space-xs);
  margin: 0;
  padding: 0;
  border: 0;
  min-width: 0;
}
.teach__kinds legend {
  margin-bottom: var(--space-xs);
  padding: 0;
  font-weight: 700;
}
.teach__kind {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: var(--touch-min);
  padding: 0 var(--space-xs);
  border: 2px solid var(--border-strong);
  border-radius: var(--radius-md);
  font-weight: 700;
  text-align: center;
  cursor: pointer;
}
.teach__kind input {
  position: absolute;
  inset: 0;
  opacity: 0;
  cursor: pointer;
}
.teach__kind--on {
  border-color: var(--signal-cyan);
  background: rgb(var(--cyan-rgb) / 0.16);
  color: var(--signal-cyan);
}
.teach__kind:focus-within {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: 2px;
}
.teach__field {
  display: grid;
  gap: var(--space-xs);
  min-width: 0;
}
.teach__field label {
  font-weight: 700;
}
.teach__field input[type='text'],
.teach__field input[type='number'] {
  min-height: var(--touch-min);
  padding: 0 var(--space-sm);
  color: var(--text);
  background: var(--surface-0);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  font: inherit;
  font-size: 1rem; /* 16px: iOS does not zoom the page on focus */
}
.teach__field input[type='text']:focus-visible,
.teach__field input[type='number']:focus-visible {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: 1px;
}
.teach__field input[type='range'] {
  width: 100%;
  min-height: var(--touch-min);
  accent-color: var(--signal-cyan);
}
.teach__field p {
  margin: 0;
}
.teach__error {
  color: var(--status-fault-text);
}
.teach__check {
  display: flex;
  align-items: center;
  gap: var(--space-sm);
  min-height: var(--touch-min);
  cursor: pointer;
}
.teach__check input {
  flex: none;
  width: 22px;
  height: 22px;
  accent-color: var(--signal-cyan);
}
.teach__counts {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--space-sm);
  margin: var(--space-sm) 0;
}
.teach__counts dt {
  color: var(--text-muted);
  font-size: var(--text-small);
  text-transform: uppercase;
  letter-spacing: var(--tracking-label);
}
.teach__counts dd {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 1.5rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.teach__dot {
  display: inline-block;
  width: 10px;
  height: 10px;
  margin-inline-end: var(--space-xs);
  border-radius: 50%;
  background: var(--status-warn);
}
.teach__dot--live {
  background: var(--status-ok);
  animation: teachBlink 1.2s steps(2, start) infinite;
}
@keyframes teachBlink {
  to { opacity: 0.25; }
}
.teach__problems {
  display: grid;
  gap: var(--space-sm);
  margin: 0 0 var(--space-sm);
  padding: 0;
  list-style: none;
}
.teach__link {
  color: var(--signal-cyan);
  font-weight: 700;
}
.teach__link--button {
  min-height: var(--touch-min);
  padding: 0 var(--space-xs);
  background: none;
  border: 0;
  font: inherit;
  font-weight: 700;
  text-decoration: underline;
  cursor: pointer;
}

/* The action bar: sticks just above the fixed E-stop dock (never over it), full-width
   56 px targets so a thumb reaches them one-handed. */
.teach__bar {
  position: sticky;
  bottom: calc(var(--dock-height) + var(--space-xs));
  z-index: 5;
  display: grid;
  grid-auto-flow: column;
  grid-auto-columns: minmax(0, 1fr);
  gap: var(--space-sm);
  padding: var(--space-sm);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  background: var(--surface-0);
}
/* With a mouse and a wide screen the bar has no thumb to serve: it sits in the flow. */
@media (min-width: 1024px) {
  .teach__bar {
    position: static;
  }
}
.teach__go {
  min-height: var(--touch-estop);
  width: 100%;
}
.teach__go--save:not(:disabled) {
  color: var(--status-ok);
  border-color: var(--status-ok);
}
.teach__go--save:hover:not(:disabled) {
  color: var(--text-on-accent);
  background: var(--status-ok);
}
.teach__go--danger {
  color: var(--status-fault-text);
  border-color: var(--status-fault);
}
.teach__go--danger:hover:not(:disabled) {
  color: var(--text-on-accent);
  background: var(--status-fault);
}
.teach__bar-note {
  grid-column: 1 / -1;
  grid-row: 2;
  margin: 0;
  color: var(--text-muted);
  font-size: var(--text-small);
}
.teach__rows {
  display: grid;
  gap: var(--space-sm);
  margin: 0;
  padding: 0;
  list-style: none;
}
.teach__row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-sm);
  padding-bottom: var(--space-sm);
  border-bottom: 1px solid var(--border);
}
.teach__row-text {
  display: grid;
  min-width: 0;
  overflow-wrap: anywhere;
}
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
@media (prefers-reduced-motion: reduce) {
  .teach__dot--live {
    animation: none;
  }
}
</style>
