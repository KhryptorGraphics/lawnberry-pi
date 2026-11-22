<template>
  <div class="tractor-view">
    <div class="page-header">
      <h1>Manual Control</h1>
      <p class="text-muted">Manual actuation of the zero-turn mower</p>
    </div>

    <div class="tractor-grid">
      <!-- Status + engine/authorization -->
      <div class="card">
        <div class="card-header">
          <h3>Status</h3>
          <span class="badge" :class="state?.emergency_stop_active ? 'badge-estop' : (state?.engine === 'running' ? 'badge-on' : 'badge-off')">
            {{ state?.emergency_stop_active ? 'E-STOP' : String(state?.engine || 'off').toUpperCase() }}
          </span>
        </div>
        <div class="card-body">
          <div class="status-rows">
            <div class="row"><span>Engine</span><strong>{{ state?.engine ?? '—' }}</strong></div>
            <div class="row"><span>Blade (PTO)</span><strong>{{ state?.blade_engaged ? 'engaged' : 'off' }}</strong></div>
            <div class="row"><span>Moving</span><strong>{{ state?.moving ? 'yes' : 'no' }}</strong></div>
            <div class="row"><span>Authorized</span><strong>{{ state?.authorized ? 'yes' : 'no' }}</strong></div>
            <div v-if="state?.interlock_reason" class="row warn" role="alert"><span>Interlock</span><strong>{{ state.interlock_reason }}</strong></div>
          </div>
          <div class="actions">
            <button
              class="btn"
              :class="state?.authorized ? 'btn-secondary' : 'btn-success'"
              :disabled="busy"
              @click="toggleAuthorize"
            >
              {{ state?.authorized ? 'Revoke' : 'Authorize' }}
            </button>
            <button class="btn btn-primary" :disabled="busy || state?.engine === 'running'" @click="startEngine">Start engine</button>
            <button class="btn btn-secondary" :disabled="busy || state?.engine !== 'running'" @click="stopEngine">Stop engine</button>
          </div>
          <div class="estop-row">
            <!-- Same function as the E-stop in the bottom bar. Never disabled. -->
            <button type="button"
                    class="btn btn-emergency"
                    aria-label="Emergency stop"
                    @click="emergencyStop"
            >
              EMERGENCY STOP
            </button>
          </div>
          <p v-if="state?.emergency_stop_active" class="hint" role="status">
            E-stop is latched. Clear it from the bar at the bottom of the screen.
          </p>
          <p v-else-if="state && !state.authorized" class="hint" role="status">
            Not authorised. Press Authorize to enable the drive, throttle and blade controls.
          </p>
        </div>
      </div>

      <!-- Drivetrain: twin-lever hydrostatic drive, one servo per lever -->
      <div class="card">
        <div class="card-header"><h3>Drivetrain</h3></div>
        <div class="card-body">
          <label class="ctl" for="tractor-left-lever">Left Lever <span>{{ leftLever.toFixed(2) }} · {{ leverLabel(leftLever) }}</span></label>
          <input
            id="tractor-left-lever"
            v-model.number="leftLever"
            :aria-valuetext="`${leftLever.toFixed(2)}, ${leverLabel(leftLever)}`"
            type="range"
            min="-1"
            max="1"
            step="0.05"
            data-testid="left-lever-slider"
            :disabled="locked"
            @input="editing = 'left'"
            @blur="releaseSlider('left')"
            @change="onLeftLever"
          >
          <div class="ctl-ends"><span>reverse</span><span>forward</span></div>

          <label class="ctl" for="tractor-right-lever">Right Lever <span>{{ rightLever.toFixed(2) }} · {{ leverLabel(rightLever) }}</span></label>
          <input
            id="tractor-right-lever"
            v-model.number="rightLever"
            :aria-valuetext="`${rightLever.toFixed(2)}, ${leverLabel(rightLever)}`"
            type="range"
            min="-1"
            max="1"
            step="0.05"
            data-testid="right-lever-slider"
            :disabled="locked"
            @input="editing = 'right'"
            @blur="releaseSlider('right')"
            @change="onRightLever"
          >
          <div class="ctl-ends"><span>reverse</span><span>forward</span></div>

          <button class="btn btn-secondary neutral-btn" :disabled="locked" @click="bothToNeutral">
            Both levers to neutral
          </button>
        </div>
      </div>

      <!-- Engine + implement -->
      <div class="card">
        <div class="card-header"><h3>Engine &amp; Implement</h3></div>
        <div class="card-body">
          <label class="ctl" for="tractor-throttle">Throttle (engine RPM) <span>{{ throttle.toFixed(2) }}</span></label>
          <input
            id="tractor-throttle"
            v-model.number="throttle"
            :aria-valuetext="`${Math.round(throttle * 100)} percent`"
            type="range"
            min="0"
            max="1"
            step="0.05"
            data-testid="throttle-slider"
            :disabled="locked"
            @input="editing = 'throttle'"
            @blur="releaseSlider('throttle')"
            @change="onThrottle"
          >
          <div class="ctl-ends"><span>idle</span><span>full</span></div>

          <span id="tractor-blade-label" class="ctl">Blade (PTO)</span>
          <button
            class="btn blade-btn"
            aria-describedby="tractor-blade-label"
            :class="state?.blade_engaged ? 'btn-danger' : 'btn-success'"
            :disabled="locked"
            @click="toggleBlade"
          >
            {{ state?.blade_engaged ? 'Disengage blade' : 'Engage blade' }}
          </button>
          <p class="hint">Blade engages only with the engine running and not reversing (both levers pulled back — a single lever back is just a pivot turn).</p>
        </div>
      </div>

      <!-- GPS -->
      <div class="card">
        <div class="card-header"><h3>GPS</h3></div>
        <div class="card-body">
          <div class="status-rows">
            <div class="row"><span>Status</span><strong>{{ gpsAccuracySummary }}</strong></div>
            <div class="row"><span>Latitude</span><strong>{{ gpsLatitude ?? '—' }}</strong></div>
            <div class="row"><span>Longitude</span><strong>{{ gpsLongitude ?? '—' }}</strong></div>
            <div class="row"><span>Satellites</span><strong>{{ gpsSatellitesDisplay }}</strong></div>
            <div class="row"><span>HDOP</span><strong>{{ gpsHdopDisplay }}</strong></div>
            <div class="row"><span>RTK</span><strong>{{ gpsRtkStatus ?? '—' }}</strong></div>
          </div>
        </div>
      </div>

      <!-- Live Camera Feed -->
      <CameraFeedCard
        :camera-error="cameraError"
        :camera-display-source="cameraDisplaySource"
        :camera-is-streaming="cameraIsStreaming"
        :camera-status-message="cameraStatusMessage"
        :camera-info="cameraInfo"
        :camera-last-frame="cameraLastFrame"
        :format-camera-fps="formatCameraFps"
        :format-camera-timestamp="formatCameraTimestamp"
        @stream-load="handleCameraStreamLoad"
        @stream-error="handleCameraStreamError"
        @retry="retryCameraFeed"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useTractorStore } from '@/stores/tractor'
import { useCameraFeed } from '@/composables/useCameraFeed'
import { useWebSocket } from '@/services/websocket'
import { useToastStore } from '@/stores/toast'
import CameraFeedCard from '@/components/control/CameraFeedCard.vue'

const tractor = useTractorStore()
const toast = useToastStore()

const state = computed(() => tractor.state)

const leftLever = ref(0)
const rightLever = ref(0)
const throttle = ref(0)
const busy = ref(false)

// Drive, throttle and blade controls are locked unless the backend says the
// operator is authorised and the E-stop is clear. Unknown state (null) locks too.
const locked = computed(
  () => busy.value || !state.value?.authorized || !!state.value?.emergency_stop_active
)

// Which slider the operator is moving right now, if any. A slider follows the
// server continuously EXCEPT while its own thumb is being dragged or its
// command is in flight, so telemetry never yanks the thumb from under a finger.
const editing = ref<'left' | 'right' | 'throttle' | null>(null)

// Per-lever Forward/Neutral/Reverse label — matches the backend's 0.05 deadband
// for `moving` (a lever isn't "moving" until it clears +/-0.05). Note this is
// distinct from state.reversing, which requires BOTH levers negative.
function leverLabel(value: number): string {
  if (value > 0.05) return 'Forward'
  if (value < -0.05) return 'Reverse'
  return 'Neutral'
}

function notify(msg: string, good = true) {
  toast.show(msg, good ? 'success' : 'error')
}

function syncFromState() {
  const s = state.value
  if (!s) return
  if (editing.value !== 'left') leftLever.value = s.left_lever
  if (editing.value !== 'right') rightLever.value = s.right_lever
  if (editing.value !== 'throttle') throttle.value = s.throttle
}

// Follow the server continuously (REST fetches and telemetry.tractor ticks),
// not only on mount.
watch(
  () => [state.value?.left_lever, state.value?.right_lever, state.value?.throttle],
  () => syncFromState()
)

function handle(result: { status?: string; reason?: string }, label: string) {
  if (result?.status === 'rejected') notify(`${label}: ${result.reason}`, false)
}

async function call(fn: () => Promise<any>, label: string) {
  busy.value = true
  try {
    handle(await fn(), label)
  } catch (e: unknown) {
    const detail = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
    notify(detail || `${label} failed`, false)
  } finally {
    busy.value = false
  }
}

// An abandoned drag (focus left without a change event) hands the slider back
// to the server value instead of freezing it.
function releaseSlider(which: 'left' | 'right' | 'throttle') {
  if (editing.value === which && !busy.value) {
    editing.value = null
    syncFromState()
  }
}

async function commit(fn: () => Promise<any>, label: string) {
  await call(fn, label)
  editing.value = null
  syncFromState() // show what the backend actually accepted
}
const onLeftLever = () => commit(() => tractor.setLeftLever(leftLever.value), 'Left lever')
const onRightLever = () => commit(() => tractor.setRightLever(rightLever.value), 'Right lever')
const onThrottle = () => commit(() => tractor.setThrottle(throttle.value), 'Throttle')
const toggleBlade = () => call(() => tractor.setBlade(!state.value?.blade_engaged), 'Blade')
const startEngine = () => call(() => tractor.startEngine(), 'Start engine')
const stopEngine = () => call(() => tractor.stopEngine(), 'Stop engine')
// Not routed through call(): the E-stop must never wait on, or be blocked by,
// the busy flag. A failed stop is reported by the app-shell E-stop control.
const emergencyStop = () => tractor.emergencyStop().catch(() => undefined)
const toggleAuthorize = () =>
  call(() => (state.value?.authorized ? tractor.revoke() : tractor.authorize()), 'Authorize')

// Convenience: snap both drive levers to neutral in one click. Instant local
// feedback (matches slider-drag UX) then a single busy-flag cycle covering
// both requests; surfaces whichever leg is rejected, if either is.
const bothToNeutral = () => {
  leftLever.value = 0
  rightLever.value = 0
  return call(async () => {
    const [left, right] = await Promise.all([tractor.setLeftLever(0), tractor.setRightLever(0)])
    return left.status === 'rejected' ? left : right
  }, 'Neutral')
}

// GPS display — telemetry.navigation is generic Pi-GPS telemetry, already
// flowing regardless of drivetrain. ponytail: same ~25-line glue as
// DashboardView.vue's gpsHdopDisplay/gpsSatellitesDisplay/gpsAccuracySummary,
// duplicated directly here rather than extracted; extract if a third
// consumer appears.
const gpsLatitude = ref<string | null>(null)
const gpsLongitude = ref<string | null>(null)
const gpsAccuracy = ref<number | null>(null)
const gpsHdop = ref<number | null>(null)
const gpsSatellites = ref<number | null>(null)
const gpsRtkStatus = ref<string | null>(null)

const hasGpsFix = computed(() => gpsLatitude.value !== null && gpsLongitude.value !== null)
const gpsHdopDisplay = computed(() => (gpsHdop.value === null ? '--' : gpsHdop.value.toFixed(2)))
const gpsSatellitesDisplay = computed(() => (gpsSatellites.value === null ? '--' : gpsSatellites.value.toString()))
const gpsAccuracySummary = computed(() => {
  if (!hasGpsFix.value) return 'NO SIGNAL'
  if (gpsAccuracy.value === null) return 'SIGNAL ACQUIRED'
  return `Accuracy ±${gpsAccuracy.value.toFixed(2)} m`
})

function applyNavigation(data: any) {
  const lat = data?.position?.latitude
  const lon = data?.position?.longitude
  if (typeof lat === 'number' && typeof lon === 'number') {
    gpsLatitude.value = lat.toFixed(6)
    gpsLongitude.value = lon.toFixed(6)
    gpsAccuracy.value = typeof data.position?.accuracy === 'number' ? data.position.accuracy : null
    gpsHdop.value =
      typeof (data.hdop ?? data.position?.hdop) === 'number' ? (data.hdop ?? data.position?.hdop) : null
    gpsSatellites.value = typeof data.position?.satellites === 'number' ? data.position.satellites : null
    gpsRtkStatus.value = data.position?.rtk_status ?? null
  } else {
    gpsLatitude.value = null
    gpsLongitude.value = null
    gpsAccuracy.value = null
    gpsHdop.value = null
    gpsSatellites.value = null
    gpsRtkStatus.value = null
  }
}

const { connect, subscribe, unsubscribe } = useWebSocket()

// Camera feed — extracted composable (see useCameraFeed.ts); this view has no
// manual-control auth session, so the MJPEG stream URL omits session_id.
const {
  cameraInfo,
  cameraError,
  cameraStatusMessage,
  cameraLastFrame,
  cameraDisplaySource,
  cameraIsStreaming,
  formatCameraFps,
  formatCameraTimestamp,
  handleCameraStreamLoad,
  handleCameraStreamError,
  startCameraFeed,
  stopCameraFeed,
  retryCameraFeed,
} = useCameraFeed()

onMounted(async () => {
  // One-time initial REST fetch for fast first paint; the store's WS
  // subscription (wired eagerly at store creation) drives everything after.
  await tractor.fetchState()
  syncFromState()

  await connect()
  subscribe('telemetry.navigation', applyNavigation)
  startCameraFeed(true).catch(() => {
    /* errors surfaced via cameraError */
  })
})
onUnmounted(() => {
  unsubscribe('telemetry.navigation')
  stopCameraFeed()
})
</script>

<style scoped>
.tractor-view { padding: 0; }
.page-header { margin-bottom: 1.5rem; }
.page-header h1 { margin-bottom: 0.25rem; }
.tractor-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1.25rem; }
.card { background: var(--secondary-dark); border: 1px solid var(--primary-light); border-radius: 8px; }
.card-header { display: flex; align-items: center; justify-content: space-between; padding: 1rem 1.25rem; background: var(--primary-dark); border-bottom: 1px solid var(--primary-light); border-radius: 8px 8px 0 0; }
.card-header h3 { margin: 0; font-size: 1.05rem; color: var(--accent-green); }
.card-body { padding: 1.25rem; }
.status-rows { display: flex; flex-direction: column; gap: 0.5rem; margin-bottom: 1rem; }
.status-rows .row { display: flex; justify-content: space-between; }
.status-rows .row span { color: var(--text-muted); }
.status-rows .row.warn strong { color: var(--danger); }
.text-muted { color: var(--text-muted); }
.actions { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.75rem; }
.estop-row { display: flex; gap: 0.5rem; align-items: center; }
.btn-emergency {
  flex: 1;
  background: var(--status-fault);
  border: 2px solid var(--text-on-accent);
  outline: 2px solid var(--status-fault);
  color: var(--text-on-accent);
  font-family: var(--font-display);
  font-weight: 800;
  font-size: 1.05rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  padding: 1rem 1.5rem;
  border-radius: var(--radius-md);
  box-shadow: 0 0 20px rgb(var(--red-rgb) / calc(0.6 * var(--glow-alpha)));
}
.btn-emergency:focus-visible { outline: 3px solid var(--text); outline-offset: 3px; }
.ctl { display: flex; justify-content: space-between; font-size: 0.9rem; color: var(--text-muted); margin: 0.75rem 0 0.25rem; font-weight: 600; }
.ctl-ends { display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--text-muted); }
/* Sliders: 44px hit area and a 28px thumb for a thumb on a phone outdoors. */
input[type="range"] {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: var(--touch-min);
  background: transparent;
  touch-action: pan-y; /* a horizontal drag moves the lever, a vertical one scrolls the page */
}
/* One rule per engine: a selector list with an unknown pseudo-element is dropped whole. */
input[type="range"]::-webkit-slider-runnable-track {
  height: 6px;
  background: var(--border-strong);
  border-radius: 3px;
}
input[type="range"]::-moz-range-track {
  height: 6px;
  background: var(--border-strong);
  border-radius: 3px;
}
input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: var(--accent-green);
  cursor: pointer;
  margin-top: -11px;
}
input[type="range"]::-moz-range-thumb {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: var(--accent-green);
  cursor: pointer;
  border: none;
}
input[type="range"]:disabled { opacity: 0.45; cursor: not-allowed; }
input[type="range"]:disabled::-webkit-slider-thumb { background: var(--status-unknown); cursor: not-allowed; }
input[type="range"]:disabled::-moz-range-thumb { background: var(--status-unknown); cursor: not-allowed; }
.blade-btn { width: 100%; }
.neutral-btn { width: 100%; margin-top: 0.75rem; }
.hint { margin-top: 0.5rem; font-size: 0.85rem; color: var(--text-muted); }
.badge { padding: 0.25rem 0.6rem; border-radius: 4px; font-size: 0.75rem; font-weight: 700; }
.badge-on { background: rgb(var(--mint-rgb) / 0.2); color: var(--accent-green); border: 1px solid var(--accent-green); }
.badge-off { background: rgba(45,55,72,0.4); color: var(--text-muted); border: 1px solid var(--primary-light); }
.badge-estop { background: rgb(var(--danger-rgb) / 0.2); color: var(--danger); border: 1px solid var(--danger); }
.btn { padding: 0.75rem 1.5rem; border: none; border-radius: 4px; font-weight: 500; cursor: pointer; transition: all 0.3s ease; }
.btn-primary { background: var(--accent-green); color: var(--primary-dark); }
.btn-secondary { background: var(--primary-light); color: var(--text-color); }
.btn-success { background: var(--accent-green); color: var(--primary-dark); }
.btn-warning { background: var(--warning); color: var(--text-on-accent); }
.btn-danger { background: var(--danger); color: var(--text-on-accent); }
.btn:hover:not(:disabled) { transform: translateY(-2px); }
.btn-emergency { min-height: var(--touch-estop); width: 100%; }
.btn:disabled { opacity: 0.6; cursor: not-allowed; }
</style>
