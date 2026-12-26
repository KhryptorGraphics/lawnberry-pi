<template>
  <div class="view">
    <div class="page-header">
      <h1>Ops</h1>
      <p class="text-muted">
        What is deployed on each host, what data has been captured, whether the stereo layer can
        place an obstacle, and when the last backup was taken. Read-only except where it says so.
      </p>
    </div>

    <p v-if="error"
       class="t-small t-text"
       role="alert"
       data-tone="fault"
       data-testid="ops-error"
    >
      {{ error }}
      <button type="button"
              class="t-btn"
              data-testid="ops-retry"
              @click="load"
      >
        Retry
      </button>
    </p>
    <p v-else-if="inventory === null" class="t-text t-muted" data-testid="ops-loading">Reading…</p>

    <template v-else>
      <PanelCard title="Models" title-id="ops-models">
        <template #badge>
          <StatusBadge :tone="modelTone" :text="modelText" prefix="Deployed" />
        </template>
        <table class="t-table" data-testid="ops-models-table">
          <thead>
            <tr>
              <th scope="col">Host</th>
              <th scope="col">Model</th>
              <th scope="col">Classes</th>
              <th scope="col">SHA-256</th>
              <th scope="col">State</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="model in inventory.models" :key="model.host" :data-testid="`ops-model-${model.host}`">
              <td>{{ model.host === 'thor' ? gpuName : model.host }}</td>
              <td>{{ model.model ?? 'not reported' }}</td>
              <td>{{ model.classes ?? 'not reported' }}</td>
              <td class="mono">{{ shortSha(model.sha256) }}</td>
              <td>
                {{ model.state }}
                <span v-if="model.detail" class="t-muted t-small"> — {{ model.detail }}</span>
              </td>
            </tr>
          </tbody>
        </table>
        <div class="deploy">
          <label for="ops-hef">Deploy a HEF path on the Pi</label>
          <input
            id="ops-hef"
            v-model="hefPath"
            type="text"
            class="t-input"
            placeholder="/apps/lawnberry-pi/data/hailo/models/yolo26s_yard1.hef"
            data-testid="ops-hef-input"
          />
          <button
            type="button"
            class="t-btn"
            :disabled="!hefPath.trim() || deploying"
            data-testid="ops-deploy"
            @click="deploy"
          >
            {{ deploying ? 'Deploying…' : 'Deploy' }}
          </button>
          <p v-if="deployMessage"
             class="t-small t-text"
             :data-tone="deployOk ? 'ok' : 'fault'"
             data-testid="ops-deploy-message"
          >
            {{ deployMessage }}
          </p>
        </div>
      </PanelCard>

      <PanelCard title="Datasets" title-id="ops-datasets">
        <dl class="t-kv">
          <dt>Recordings</dt>
          <dd data-testid="ops-recordings">
            {{ inventory.datasets.recordings }} (newest
            {{ when(inventory.datasets.newest_recording_at) }})
          </dd>
          <dt>Captures</dt>
          <dd data-testid="ops-captures">
            {{ inventory.datasets.captures }} (newest {{ when(inventory.datasets.newest_capture_at) }})
          </dd>
          <dt>Data root</dt>
          <dd class="mono">{{ inventory.datasets.root }}</dd>
        </dl>
        <div class="row-buttons">
          <button type="button"
                  class="t-btn"
                  data-testid="ops-capture-start"
                  @click="capture(true)"
          >
            Start capture
          </button>
          <button type="button"
                  class="t-btn"
                  data-testid="ops-capture-stop"
                  @click="capture(false)"
          >
            Stop capture
          </button>
          <button type="button"
                  class="t-btn"
                  data-testid="ops-recording-start"
                  @click="record(true)"
          >
            Start recording
          </button>
          <button type="button"
                  class="t-btn"
                  data-testid="ops-recording-stop"
                  @click="record(false)"
          >
            Stop recording
          </button>
        </div>
        <p v-if="dataMessage"
           class="t-small t-text"
           :data-tone="dataOk ? 'ok' : 'fault'"
           data-testid="ops-data-message"
        >
          {{ dataMessage }}
        </p>
        <template v-if="missing.length > 0">
          <p class="t-small t-text" data-tone="warn">Not in this recording:</p>
          <ul class="sessions t-small" data-testid="ops-recording-missing">
            <li v-for="line in missing" :key="line">{{ line }}</li>
          </ul>
        </template>
        <h3 class="t-sub__title">Recorded sessions</h3>
        <p v-if="sessions.length === 0" class="t-muted t-small" data-testid="ops-no-sessions">
          No sessions yet.
        </p>
        <ul v-else class="sessions" data-testid="ops-sessions">
          <li v-for="session in sessions" :key="session.session_id ?? session.name">
            {{ sessionText(session) }}
          </li>
        </ul>
      </PanelCard>

      <PanelCard title="Stereo calibration" title-id="ops-calibration">
        <template #badge>
          <StatusBadge
            :tone="calibrationReady ? 'ok' : 'warn'"
            :text="calibrationReady ? 'Ready' : 'Not ready'"
            prefix="Stereo"
          />
        </template>
        <dl class="t-kv">
          <dt>Calibration file</dt>
          <dd class="mono" data-testid="ops-calibration-path">{{ calibration.path }}</dd>
          <dt>Present</dt>
          <dd>{{ calibration.present ? 'yes' : 'no' }}</dd>
          <dt>RMS reprojection error</dt>
          <dd data-testid="ops-calibration-rms">{{ calibration.rms ?? 'not reported' }}</dd>
          <dt>Baseline</dt>
          <dd>{{ calibration.baseline_m === null ? 'not reported' : `${calibration.baseline_m} m` }}</dd>
          <dt>Taken</dt>
          <dd>{{ calibration.created_at ?? 'not reported' }}</dd>
          <dt>Mount</dt>
          <dd class="mono" data-testid="ops-calibration-mount">{{ mountText }}</dd>
        </dl>
        <p v-if="calibration.detail" class="t-small t-text" data-tone="warn">
          {{ calibration.detail }}
        </p>
        <p class="t-small t-muted">
          The calibration is run on the {{ gpuName }} with <code>scripts/stereo_calibrate.py</code>; the mount
          is measured on the mower with <code>scripts/stereo_geometry.py</code>.
        </p>
        <button type="button"
                class="t-btn"
                data-testid="ops-calibration-check"
                @click="checkCalibration"
        >
          Check readiness
        </button>
        <p v-if="calibrationCheck"
           class="t-small t-text"
           :data-tone="calibrationCheck.ready ? 'ok' : 'warn'"
           data-testid="ops-calibration-result"
        >
          {{ calibrationCheck.ready ? 'Ready: a result can be placed.' :
            `Not ready: ${calibrationCheck.problems.join('; ')}.` }}
        </p>
      </PanelCard>

      <PanelCard title="Backup" title-id="ops-backup">
        <dl class="t-kv">
          <dt>Newest backup</dt>
          <dd data-testid="ops-backup-newest">{{ when(inventory.backup.newest_at) }}</dd>
          <dt>Backups kept</dt>
          <dd>{{ inventory.backup.count }}</dd>
          <dt>Timer</dt>
          <dd class="mono">{{ inventory.backup.timer }} — next run {{ inventory.backup.next_run ?? 'not scheduled' }}</dd>
          <dt>Destination</dt>
          <dd class="mono">{{ inventory.backup.path }}</dd>
        </dl>
        <button
          type="button"
          class="t-btn"
          :disabled="!inventory.backup.privileged || backingUp"
          data-testid="ops-backup-now"
          @click="backup"
        >
          {{ backingUp ? 'Backing up…' : 'Back up now' }}
        </button>
        <p v-if="backupMessage"
           class="t-small t-text"
           :data-tone="backupOk ? 'ok' : 'fault'"
           data-testid="ops-backup-message"
        >
          {{ backupMessage }}
        </p>
        <p v-else-if="!inventory.backup.privileged" class="t-small t-muted" data-testid="ops-backup-hint">
          Disabled: the backend answers <q>OPS_ALLOW_PRIVILEGED is not enabled</q>. Set it in
          <code>.env</code> and restart <code>lawnberry-backend</code> to allow this.
        </p>
      </PanelCard>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import PanelCard from '@/components/controllers/PanelCard.vue'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import {
  checkOpsCalibration,
  getOpsInventory,
  getRecordingSessions,
  loadAiModel,
  runOpsBackup,
  startCapture,
  startRecording,
  stopCapture,
  stopRecording,
} from '@/services/api'
import type { OpsCalibrationCheck, OpsInventory, RecordingSession } from '@/types/ops'
import { describeApiFailure, failureText } from '@/utils/apiError'
import type { Tone } from '@/utils/controllerView'
import { gpuHostName } from '@/utils/gpuHost'

const inventory = ref<OpsInventory | null>(null)
const error = ref<string | null>(null)
const sessions = ref<RecordingSession[]>([])

const hefPath = ref('')
const deploying = ref(false)
const deployMessage = ref<string | null>(null)
const deployOk = ref(false)

const dataMessage = ref<string | null>(null)
const dataOk = ref(false)
const missing = ref<string[]>([])

const calibrationCheck = ref<OpsCalibrationCheck | null>(null)
const backingUp = ref(false)
const backupMessage = ref<string | null>(null)
const backupOk = ref(false)

const gpuName = computed(() => gpuHostName(inventory.value))
const calibration = computed(() => inventory.value?.calibration ?? {
  path: '', present: false, rms: null, baseline_m: null, created_at: null, mount: null, detail: null,
})
const calibrationReady = computed(() => calibrationCheck.value?.ready ?? false)

const modelTone = computed<Tone>(() => {
  const states = (inventory.value?.models ?? []).map((model) => model.state)
  if (states.includes('missing')) return 'fault'
  if (states.some((state) => state !== 'deployed' && state !== 'online')) return 'warn'
  return 'ok'
})
const modelText = computed(() => {
  const deployed = (inventory.value?.models ?? []).filter((model) => model.state === 'deployed').length
  return deployed === 0 ? 'Nothing deployed' : `${deployed} deployed`
})

const mountText = computed(() => {
  const mount = calibration.value.mount
  if (!mount) return 'not measured'
  return Object.entries(mount).map(([key, value]) => `${key}=${value}`).join(' ')
})

function shortSha(sha: string | null | undefined): string {
  return sha ? `${sha.slice(0, 12)}…` : 'not reported'
}

function when(iso: string | null | undefined): string {
  if (!iso) return 'never'
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString([], { hour12: false })
}

async function load() {
  error.value = null
  try {
    inventory.value = await getOpsInventory()
  } catch (e) {
    error.value = failureText(describeApiFailure(e), 'Could not read the inventory')
    return
  }
  try {
    sessions.value = (await getRecordingSessions()).sessions ?? []
  } catch {
    // The session list is a convenience; its absence must not hide the inventory.
    sessions.value = []
  }
}

async function deploy() {
  deploying.value = true
  deployMessage.value = null
  try {
    const result = await loadAiModel(hefPath.value.trim())
    deployOk.value = Boolean(result.success)
    deployMessage.value = result.success
      ? `Deployed ${result.model_name ?? 'the model'}.`
      : (result.message ?? 'The backend refused the model.')
    if (result.success) await load()
  } catch (e) {
    deployOk.value = false
    deployMessage.value = failureText(describeApiFailure(e), 'Deploy')
  } finally {
    deploying.value = false
  }
}

function sessionText(session: RecordingSession): string {
  const text = `${session.name ?? session.session_id} — started ${when(session.start_time ?? null)}, ${session.frame_count ?? 0} frames`
  return session.ended_because ? `${text}, ended by itself: ${session.ended_because}` : text
}

async function capture(start: boolean) {
  dataMessage.value = null
  missing.value = []
  try {
    const name = `capture_${new Date().toISOString().replace(/[:.]/g, '-')}`
    await (start ? startCapture(name) : stopCapture())
    dataOk.value = true
    dataMessage.value = start ? `Capturing as ${name}.` : 'Capture stopped.'
    await load()
  } catch (e) {
    dataOk.value = false
    dataMessage.value = failureText(describeApiFailure(e), start ? 'Start capture' : 'Stop capture')
  }
}

async function record(start: boolean) {
  dataMessage.value = null
  missing.value = []
  try {
    const name = `session_${new Date().toISOString().replace(/[:.]/g, '-')}`
    const session = await (start ? startRecording(name) : stopRecording())
    dataOk.value = true
    dataMessage.value = start
      ? `Recording as ${name}.`
      : `Recording stopped: ${session.frame_count ?? 0} frames.`
    missing.value = session.missing ?? []
    await load()
  } catch (e) {
    dataOk.value = false
    dataMessage.value = failureText(describeApiFailure(e), start ? 'Start recording' : 'Stop recording')
  }
}

async function checkCalibration() {
  try {
    calibrationCheck.value = await checkOpsCalibration()
  } catch (e) {
    calibrationCheck.value = {
      calibration: calibration.value,
      detections_active: false,
      ready: false,
      problems: [failureText(describeApiFailure(e), 'Calibration check')],
    }
  }
}

async function backup() {
  backingUp.value = true
  backupMessage.value = null
  try {
    const result = await runOpsBackup()
    backupOk.value = result.ok
    backupMessage.value = result.ok
      ? `Backup finished (${result.last_line ?? 'ok'}).`
      : `Backup failed (exit ${result.exit}): ${result.last_line ?? 'no output'}`
    if (result.ok) await load()
  } catch (e) {
    // The 403's own words: "not enabled" is a deployment fact, not a failure to retry.
    backupOk.value = false
    backupMessage.value = failureText(describeApiFailure(e), 'Backup')
  } finally {
    backingUp.value = false
  }
}

onMounted(load)
</script>

<style scoped>
.view { padding: 0; }
.page-header { margin-bottom: 1rem; }
.page-header h1 { margin: 0 0 0.25rem; }
.text-muted { color: var(--text-muted); }
.mono { font-family: var(--font-mono, monospace); }
.deploy { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-sm); margin-top: var(--space-md); }
.deploy label { flex-basis: 100%; }
.row-buttons { display: flex; flex-wrap: wrap; gap: var(--space-sm); margin: var(--space-sm) 0; }
.sessions { margin: 0; padding-left: 1.25rem; }
</style>
