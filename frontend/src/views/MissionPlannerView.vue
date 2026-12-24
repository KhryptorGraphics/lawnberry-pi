<template>
  <div class="mission-planner-view">
    <header class="page-header">
      <h1>Mission Planner</h1>
      <p class="text-muted">Draw waypoints on the map, save them as a mission, then start it.</p>
    </header>

    <div class="map-toolbar">
      <label class="follow-toggle"><input v-model="followMower" type="checkbox"> Follow mower</label>
      <button
        class="btn btn-secondary"
        :disabled="!mowerLatLng"
        aria-label="Recenter map on mower"
        @click="recenterToMower"
      >
        Recenter
      </button>
      <button
        class="btn btn-secondary"
        :disabled="missionStore.waypoints.length === 0"
        aria-label="Undo last waypoint"
        @click="undoLastWaypoint"
      >
        Undo last
      </button>
      <button
        class="btn btn-danger"
        :disabled="missionStore.waypoints.length === 0"
        aria-label="Clear all waypoints"
        @click="clearAllWaypoints"
      >
        Clear all
      </button>
      <span class="gps-accuracy" data-testid="gps-accuracy">GPS accuracy: {{ accuracyText }}</span>
    </div>
    <div class="map-container">
      <MissionMap
        ref="missionMapRef"
        :waypoints="missionStore.waypoints"
        :mower-position="mowerPosition"
        :follow-mower="followMower"
        :planned-path="plannedPath"
        @add-waypoint="handleAddWaypoint"
        @update-waypoint="handleUpdateWaypoint"
        @remove-waypoint="handleRemoveWaypoint"
      />
    </div>
    <PositionTrust class="mission-trust" :position="navPosition" />
    <!-- The same read-only coverage preview as the Maps page: it plans and draws, it starts nothing. -->
    <CoveragePreviewPanel class="mission-preview" :unsaved="mapStore.hasUnsavedChanges" @path="plannedPath = $event" />
    <MissionWaypointList />

    <section class="card mission-panel" :class="{ 'mission-panel--live': missionIsLive }" aria-labelledby="mission-title">
      <div class="card-header"><h2 id="mission-title">Mission</h2></div>
      <div class="card-body">
        <div class="create">
          <label for="mission-name-input" class="field-label">Mission name</label>
          <input
            id="mission-name-input"
            v-model="missionName"
            class="form-control"
            placeholder="Mission Name"
          >
          <button
            class="btn btn-primary"
            :disabled="!missionName || missionStore.waypoints.length === 0"
            @click="createMission"
          >
            Create Mission
          </button>
          <p v-if="missionStore.waypoints.length === 0" class="hint">Add at least one waypoint on the map to create a mission.</p>
        </div>

        <div class="saved" data-testid="mission-list">
          <h3>Saved missions</h3>
          <p v-if="missionStore.loading" class="hint" role="status">Loading missions from the mower…</p>
          <p
            v-else-if="missionStore.loadError"
            class="notice notice--fault"
            role="alert"
            data-testid="mission-load-error"
          >
            {{ missionStore.loadError }}
          </p>
          <p v-else-if="missionStore.missions.length === 0" class="hint" data-testid="mission-empty">
            The mower holds no missions. Missions live in the backend's memory, so a backend restart clears them.
          </p>
          <ul v-else class="mission-items">
            <li v-for="m in missionStore.missions" :key="m.id">
              <button
                type="button"
                class="mission-item"
                :aria-pressed="missionStore.currentMission?.id === m.id"
                @click="missionStore.selectMission(m.id)"
              >
                <span class="mission-item-name">{{ m.name }}</span>
                <span class="mission-item-meta">
                  {{ m.waypoints.length }} waypoints · {{ statusLabel(missionStore.statuses[m.id]?.status ?? 'idle') }}
                </span>
              </button>
            </li>
          </ul>
        </div>

        <div
          v-if="missionStore.currentMission"
          class="status"
          aria-live="polite"
          data-testid="mission-status"
        >
          <h3>{{ missionStore.currentMission.name }}</h3>
          <p class="status-line">
            <span class="badge" :class="`badge--${missionStore.missionStatus || 'idle'}`" data-testid="mission-status-badge">
              {{ statusLabel(missionStore.missionStatus) }}
            </span>
            <span class="tabular" data-testid="mission-progress">
              {{ missionStore.progress.toFixed(0) }}%<template v-if="missionStore.waypointIndex !== null">
                · waypoint {{ missionStore.waypointIndex + 1 }} of {{ missionStore.currentMission.waypoints.length }}</template>
            </span>
          </p>
          <p
            v-if="missionStore.currentHold"
            class="notice"
            :class="{ 'notice--fault': missionStore.currentHold.cause === 'sensor' }"
            :role="missionStore.currentHold.cause === 'sensor' ? 'alert' : 'status'"
            data-testid="mission-hold"
          >
            <strong>{{ HOLD_TITLE }}</strong> {{ holdText(missionStore.currentHold) }}
          </p>
          <!-- The backend's own reason, when it sends one, replaces the inference below. -->
          <p
            v-if="missionStore.missionStatus === 'paused' && missionStore.currentReason?.pause"
            class="notice"
            :class="{ 'notice--fault': missionStore.currentReason.pause === 'estop' }"
            :role="missionStore.currentReason.pause === 'estop' ? 'alert' : 'status'"
            data-testid="paused-reason"
          >
            <strong>{{ reasonWords(missionStore.currentReason.pause) }}.</strong>
            {{ missionStore.currentReason.detail }} {{ RESUME_NOTE }}
          </p>
          <p
            v-else-if="missionStore.pausedByEstop"
            class="notice notice--fault"
            role="alert"
            data-testid="paused-by-estop"
          >
            <strong>Paused by E-stop.</strong>
            The backend parks a running mission as paused when the E-stop latches, and does not record the cause,
            so this is read from the latch. Clearing the E-stop does not restart it. {{ RESUME_NOTE }}
          </p>
          <p v-else-if="missionStore.missionStatus === 'paused'" class="notice" data-testid="paused-note">
            Paused. {{ RESUME_NOTE }}
          </p>
          <p
            v-if="missionStore.missionStatus === 'failed' && missionStore.currentReason?.failure"
            class="notice notice--fault"
            role="alert"
            data-testid="failed-reason"
          >
            <strong>Failed: {{ reasonWords(missionStore.currentReason.failure).toLowerCase() }}.</strong>
            {{ missionStore.currentReason.detail }}
          </p>
          <p
            v-else-if="missionStore.missionStatus === 'failed'"
            class="notice notice--fault"
            role="alert"
            data-testid="mission-failed"
          >
            Failed. The backend does not report why. Check that the engine is running and the E-stop is clear, then start it again.
          </p>
        </div>

        <p
          v-if="missionStore.lastError"
          class="notice notice--fault"
          role="alert"
          data-testid="mission-error"
        >
          {{ missionStore.lastError }}
        </p>

        <div class="actions">
          <button
            class="btn btn-success"
            :disabled="startDisabled"
            :aria-describedby="startDisabledWhy ? 'start-why' : undefined"
            data-testid="mission-start"
            @click="startMission"
          >
            Start Mission
          </button>
          <button
            class="btn btn-warning"
            :disabled="missionActionBusy || missionStore.missionStatus !== 'running'"
            data-testid="mission-pause"
            @click="pauseMission"
          >
            Pause
          </button>
          <button
            class="btn btn-info"
            :disabled="missionActionBusy || missionStore.missionStatus !== 'paused' || !!missionStore.resumeRefusal"
            :aria-describedby="missionStore.resumeRefusal ? 'resume-why' : undefined"
            :aria-label="RESUME_BUTTON_ARIA"
            data-testid="mission-resume"
            @click="resumeMission"
          >
            {{ RESUME_BUTTON_LABEL }}
          </button>
          <button
            class="btn btn-danger"
            :disabled="missionActionBusy || !missionStore.currentMission"
            data-testid="mission-abort"
            @click="abortMission"
          >
            Abort
          </button>
        </div>
        <p
          v-if="startDisabledWhy"
          id="start-why"
          class="hint"
          data-testid="start-why"
        >
          {{ startDisabledWhy }}
        </p>
        <p
          v-if="missionStore.resumeRefusal && missionStore.missionStatus === 'paused'"
          id="resume-why"
          class="hint"
          data-testid="resume-why"
        >
          {{ missionStore.resumeRefusal }}
        </p>
      </div>
    </section>
    <ReturnHomeCard />
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted, computed } from 'vue';
import MissionWaypointList from '@/components/MissionWaypointList.vue';
import MissionMap from '@/components/mission/MissionMap.vue';
import ReturnHomeCard from '@/components/mission/ReturnHomeCard.vue';
import { useMissionStore } from '@/stores/mission';
import { useTractorStore } from '@/stores/tractor';
import {
  HOLD_TITLE,
  holdText,
  RESUME_BUTTON_ARIA,
  RESUME_BUTTON_LABEL,
  RESUME_CONFIRM_BUTTON,
  RESUME_CONFIRM_CANCEL,
  RESUME_CONFIRM_TITLE,
  RESUME_DONE,
  RESUME_NOTE,
  missionReasonWords,
  resumeConfirmMessage,
} from '@/utils/missionText';
import { useMapStore } from '@/stores/map';
import { useToastStore } from '@/stores/toast';
import { useConfirmStore } from '@/stores/confirm';
import PositionTrust from '@/components/ui/PositionTrust.vue';
import CoveragePreviewPanel from '@/components/map/CoveragePreviewPanel.vue';
import { useWebSocket } from '@/services/websocket';

const missionStore = useMissionStore();
const tractor = useTractorStore();
const mapStore = useMapStore();
const toast = useToastStore();
const confirmStore = useConfirmStore();
// The latest position block: fix freshness and heading with its source or reason.
const navPosition = ref<Record<string, unknown> | null>(null);
const plannedPath = ref<Array<[number, number]>>([]);
const telemetrySocket = useWebSocket('telemetry');

const missionMapRef = ref<any>(null);
const followMower = ref(true);
// Guards start/pause/resume/abort against double-submit — these trigger
// real autonomous motion, so a duplicate click while one is in flight is a
// safety-relevant risk, not just a UX nicety.
const missionActionBusy = ref(false);
const mowerLatLng = ref<[number, number] | null>(null);
const gpsAccuracyMeters = ref<number | null>(null);
const missionName = ref('');
const restPollTimer = ref<number | null>(null);
const lastWsUpdateAt = ref<number>(0);

let navigationHandler: ((payload: any) => void) | null = null;
let componentDestroyed = false;

onMounted(async () => {
  componentDestroyed = false;

  // What the mower actually holds: a paused mission must be reachable after a reload,
  // and the start gate needs the tractor's state.
  void tractor.fetchState().catch(() => undefined);
  void missionStore.loadMissions();

  // Ensure configuration for initial center
  if (!mapStore.configuration) {
    try {
      await mapStore.loadConfiguration('default');
    } catch (error) {
      console.error('Failed to load map configuration on mount:', error);
    }
  }

  // Telemetry subscription for live mower position
  try {
    await telemetrySocket.connect();
    navigationHandler = (payload: any) => {
      if (componentDestroyed) return;
      const pos = payload?.position;
      navPosition.value = pos && typeof pos === 'object' ? pos : null;
      const lat = Number(pos?.latitude);
      const lon = Number(pos?.longitude);
      if (Number.isFinite(lat) && Number.isFinite(lon)) {
        mowerLatLng.value = [lat, lon];
        gpsAccuracyMeters.value = metres(pos?.accuracy);
        lastWsUpdateAt.value = Date.now();
      }
    };
    telemetrySocket.subscribe('telemetry.navigation', navigationHandler);
  } catch (error) {
    console.warn('Failed to initialize telemetry socket for mission planner:', error);
  }

  // REST fallback polling for environments that block WebSockets (e.g., some Cloudflare setups)
  restPollTimer.value = window.setInterval(async () => {
    try {
      // If we have not received a websocket update within 5 seconds, poll REST
      if (Date.now() - lastWsUpdateAt.value < 5000) return;
      const res = await fetch('/api/v2/dashboard/telemetry', { headers: { 'Cache-Control': 'no-cache' } })
      if (!res.ok) return
      const data = await res.json()
      navPosition.value = data?.position && typeof data.position === 'object' ? data.position : null
      const lat = Number(data?.position?.latitude)
      const lon = Number(data?.position?.longitude)
      if (Number.isFinite(lat) && Number.isFinite(lon)) {
        mowerLatLng.value = [lat, lon]
        gpsAccuracyMeters.value = metres(data?.position?.accuracy)
      }
    } catch {/* ignore */}
  }, 2000)
});

onUnmounted(() => {
  componentDestroyed = true;

  if (navigationHandler) {
    telemetrySocket.unsubscribe('telemetry.navigation', navigationHandler);
    navigationHandler = null;
  }
  telemetrySocket.disconnect();
  missionStore.stopStatusPolling();

  if (restPollTimer.value) {
    clearInterval(restPollTimer.value)
    restPollTimer.value = null
  }
});

// A reported accuracy in metres, or null when there is none: Number(null) is 0, and an
// unknown accuracy is never shown (or drawn) as a perfect one.
function metres(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

const accuracyText = computed(() =>
  gpsAccuracyMeters.value === null ? 'unknown' : `${gpsAccuracyMeters.value.toFixed(2)} m`
);

const mowerPosition = computed(() => {
  if (!mowerLatLng.value) return null;
  return {
    lat: mowerLatLng.value[0],
    lon: mowerLatLng.value[1],
    accuracy: gpsAccuracyMeters.value ?? 0, // 0: no accuracy circle is drawn
  };
});

function handleAddWaypoint(lat: number, lon: number) {
  missionStore.addWaypoint(lat, lon);
}

function handleUpdateWaypoint(waypoint: any) {
  missionStore.updateWaypoint(waypoint);
}

function handleRemoveWaypoint(id: string) {
  missionStore.removeWaypoint(id);
}

function recenterToMower() {
  if (mowerLatLng.value && missionMapRef.value) {
    missionMapRef.value.recenter(mowerLatLng.value[0], mowerLatLng.value[1], 18);
  }
}

const createMission = () => {
  if (missionName.value) {
    missionStore.createMission(missionName.value);
  }
};

async function clearAllWaypoints() {
  if (missionStore.waypoints.length && await confirmStore.ask('Clear all waypoints from this mission plan?')) {
    missionStore.clearWaypoints();
  }
}

function undoLastWaypoint() {
  missionStore.removeLastWaypoint();
}

const STATUS_LABELS: Record<string, string> = {
  '': 'Not started',
  idle: 'Not started',
  starting: 'Starting…',
  running: 'Running',
  paused: 'Paused',
  completed: 'Completed',
  aborted: 'Aborted',
  failed: 'Failed',
};
const statusLabel = (status: string) => STATUS_LABELS[status] ?? status;

// The backend's MissionReason values, in words: one table for the whole app.
const reasonWords = missionReasonWords;

const busyStatuses = ['starting', 'running', 'paused'];
// A mission in flight puts its controls first on a phone, above the map.
const missionIsLive = computed(() => !!missionStore.currentMission && busyStatuses.includes(missionStore.missionStatus));
const startDisabledWhy = computed(() => {
  if (!missionStore.currentMission) return 'Create or select a mission first.';
  if (busyStatuses.includes(missionStore.missionStatus)) return '';
  return missionStore.startRefusal ?? '';
});
const startDisabled = computed(
  () =>
    missionActionBusy.value ||
    !missionStore.currentMission ||
    busyStatuses.includes(missionStore.missionStatus) ||
    !!missionStore.startRefusal
);

// Each of these can cause real autonomous motion or stop it; a duplicate click
// while one is in flight is refused, and the reason for a refusal stays on screen.
async function guarded(action: () => Promise<boolean>, done: string) {
  if (missionActionBusy.value) return;
  missionActionBusy.value = true;
  try {
    const ok = await action();
    if (ok) toast.show(done, 'success');
  } finally {
    missionActionBusy.value = false;
  }
}

const startMission = async () => {
  if (missionActionBusy.value) return;
  missionActionBusy.value = true;
  try {
    // "Mission started" only once the backend reports it running.
    const { ok } = await missionStore.startCurrentMission();
    if (ok) toast.show('Mission running', 'success');
  } finally {
    missionActionBusy.value = false;
  }
};
const pauseMission = () => guarded(() => missionStore.pauseCurrentMission(), 'Mission paused');
const resumeMission = async () => {
  if (missionActionBusy.value) return;
  // A resume drives the mower again: always ask first (wording: utils/missionText.ts).
  const ok = await confirmStore.ask({
    title: RESUME_CONFIRM_TITLE,
    message: resumeConfirmMessage('mission', missionStore.waypointIndex === null ? null : missionStore.waypointIndex + 1),
    confirmLabel: RESUME_CONFIRM_BUTTON,
    cancelLabel: RESUME_CONFIRM_CANCEL,
    danger: true,
  });
  if (!ok) return;
  await guarded(() => missionStore.resumeCurrentMission(), `Mission ${RESUME_DONE}`);
};
const abortMission = async () => {
  if (missionActionBusy.value) return;
  if (!(await confirmStore.ask({ message: 'Abort this mission? It cannot be resumed afterwards.', confirmLabel: 'Abort mission', cancelLabel: 'Keep it', danger: true }))) return;
  await guarded(() => missionStore.abortCurrentMission(), 'Mission aborted');
};

</script>

<style scoped>
.visually-hidden {
  position: absolute;
  left: -9999px;
  width: 1px;
  height: 1px;
  overflow: hidden;
}
.mission-planner-view {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}
.map-container {
  height: 500px;
  width: 100%;
  background: var(--surface-2); /* Dark background for loading state */
}
.mission-controls {
  display: flex;
  gap: 1rem;
  align-items: center;
}
.map-toolbar { display:flex; gap:1rem; align-items:center; }
.follow-toggle { display:flex; align-items:center; gap:.4rem; }
</style>
<style scoped>
.mission-planner-view {
  display: flex;
  flex-direction: column;
  gap: var(--space-md);
  min-width: 0;
}
.page-header h1 { margin-bottom: var(--space-xs); }
.page-header p { margin: 0; }
.visually-hidden { position: absolute; left: -9999px; width: 1px; height: 1px; overflow: hidden; }
.map-toolbar { display: flex; flex-wrap: wrap; gap: var(--space-sm); align-items: center; }
.map-toolbar .btn { padding: 0.5rem 1rem; }
.follow-toggle { display: flex; align-items: center; gap: var(--space-sm); min-height: var(--touch-min); }
.follow-toggle input { width: 24px; height: 24px; accent-color: var(--accent-green); }
.gps-accuracy { color: var(--text-muted, inherit); }
.map-container {
  /* Tall enough to place waypoints, short enough that a phone page still scrolls past it. */
  height: clamp(280px, 55vh, 520px);
  width: 100%;
  background: var(--surface-2); /* Dark background for loading state */
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  overflow: hidden;
}
.mission-panel { margin-bottom: 0; }
@media (max-width: 899px) {
  .mission-panel--live { order: -1; }
}
.mission-panel h2 { margin: 0; font-size: var(--text-heading); color: var(--accent-green); }
.mission-panel h3 { font-size: var(--text-body); margin-bottom: var(--space-sm); }
.field-label { display: block; font-weight: 600; margin-bottom: var(--space-xs); }
.create { display: flex; flex-direction: column; gap: var(--space-sm); margin-bottom: var(--space-md); }
.create .btn { align-self: flex-start; }
.hint { color: var(--text-muted); font-size: var(--text-label); margin: 0; }
.saved { margin-bottom: var(--space-md); }
.mission-items { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: var(--space-sm); }
.mission-item {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  width: 100%;
  min-height: var(--touch-min);
  padding: var(--space-sm) var(--space-md);
  background: var(--surface-0);
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  text-align: left;
  cursor: pointer;
  font: inherit;
}
.mission-item[aria-pressed='true'] { border-color: var(--accent-green); }
.mission-item:hover { border-color: var(--accent-green); }
.mission-item-name { font-weight: 600; overflow-wrap: anywhere; }
.mission-item-meta { color: var(--text-muted); font-size: var(--text-small); }
.status { margin-bottom: var(--space-md); }
.status-line { display: flex; flex-wrap: wrap; gap: var(--space-sm); align-items: center; margin-bottom: var(--space-sm); }
.tabular { font-variant-numeric: tabular-nums; }
.badge { padding: 0.25rem 0.6rem; border-radius: var(--radius-sm); font-size: 0.75rem; font-weight: 700; border: 1px solid var(--border-strong); background: var(--surface-2); color: var(--text-muted); }
.badge--running, .badge--completed { border-color: var(--accent-green); color: var(--accent-green); background: rgb(var(--mint-rgb) / 0.2); }
.badge--paused, .badge--starting { border-color: var(--warning); color: var(--warning); background: rgb(var(--amber-rgb) / 0.15); }
.badge--failed, .badge--aborted { border-color: var(--danger); color: var(--status-fault-text); background: rgb(var(--danger-rgb) / 0.2); }
.notice { margin: 0 0 var(--space-sm); padding: var(--space-sm) var(--space-md); border: 1px solid var(--warning); border-radius: var(--radius-sm); background: rgb(var(--amber-rgb) / 0.12); font-size: var(--text-label); overflow-wrap: anywhere; }
.notice--fault { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.12); }
.actions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-sm); }
.actions .btn { width: 100%; margin-bottom: 0; }
@media (min-width: 720px) {
  .actions { grid-template-columns: repeat(4, minmax(0, 1fr)); }
}
@media (max-width: 480px) {
  .map-toolbar .btn { width: auto; margin-bottom: 0; }
  .create .btn { width: 100%; align-self: stretch; margin-bottom: 0; }
}
.mission-trust { margin: var(--space-sm) 0; }
.mission-preview { margin: var(--space-md) 0; }
</style>
