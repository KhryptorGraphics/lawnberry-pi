<template>
  <div class="tractor-view">
    <header class="page-header">
      <h1>Manual Control</h1>
      <p class="text-muted">Drive levers, throttle and blade of the zero-turn mower. No starter: the engine is started with the key.</p>
    </header>

    <!-- Tilt protection cannot act on today's hardware: said at the top, always, until it can. -->
    <TiltWarning
      class="tilt-top"
      dialect="ready-room"
      :roll="tiltRoll"
      :pitch="tiltPitch"
      :protection-active="state?.tilt_protection_active ?? null"
      :backend-detail="state?.tilt?.detail ?? null"
    />

    <!-- What is wrong comes first, in words. Each banner is one fact the operator needs now. -->
    <div
      v-if="configDisabled"
      class="banner banner--fault"
      role="alert"
      data-testid="banner-disabled"
    >
      <strong>Tractor disabled in config.</strong>
      config/tractor.yaml has <code>enabled: false</code>, so the backend refuses drive, throttle, blade,
      authorise and start commands. Stop, release and the E-stop still work. Set
      <code>enabled: true</code> and restart the backend to use the mower.
    </div>
    <StopUnconfirmedBanner
      v-if="tractor.stopUnconfirmed"
      class="stop-banner"
      :outputs="tractor.stopUnconfirmedFor"
      :detail="tractor.stopUnconfirmedDetail"
      :age-s="linkAgeMs === null ? null : linkAgeMs / 1000"
    />
    <div
      v-if="state?.emergency_stop_active"
      class="banner banner--fault"
      role="alert"
      data-testid="banner-estop"
    >
      <strong>E-stop latched.</strong>
      Drive, throttle, blade and start are locked. Clear the E-stop from the bar at the bottom of the screen;
      the mower then stays unauthorised until you authorise it again.
    </div>
    <div
      v-if="state?.blade_dropped_reason && !state.blade_engaged"
      class="banner banner--warn"
      role="alert"
      data-testid="banner-blade-dropped"
    >
      <strong>The mower switched the blade off.</strong>
      Reason: {{ state.blade_dropped_reason }}. It stays off until you engage it again here.
    </div>
    <div
      v-if="state && linkStale"
      class="banner banner--warn"
      role="alert"
      data-testid="banner-stale"
    >
      <strong>Telemetry is stale ({{ linkAgeText }}).</strong>
      This screen may not show what the mower is doing, so drive, throttle, blade and start are locked until it
      reports again. Neutral, blade off and the E-stop still work.
    </div>
    <div
      v-if="!state"
      class="banner banner--warn"
      role="status"
      data-testid="banner-unknown"
    >
      <strong>{{ tractor.error ? 'The mower did not answer.' : 'Waiting for the mower.' }}</strong>
      State is unknown, so nothing is shown as safe and the controls that can cause motion are locked.
    </div>

    <div class="tractor-grid">
      <!-- One picture of the machine -->
      <section class="card machine" aria-labelledby="machine-title">
        <div class="card-header head">
          <h3 id="machine-title">Machine</h3>
          <span class="badge" :class="statusBadge.cls" data-testid="machine-badge">{{ statusBadge.text }}</span>
        </div>
        <div class="card-body">
          <dl class="facts facts--grid" data-testid="machine-facts">
            <div class="fact">
              <dt>Left lever</dt>
              <dd data-testid="fact-left">{{ leverFact(state?.left_lever) }}</dd>
            </div>
            <div class="fact">
              <dt>Right lever</dt>
              <dd data-testid="fact-right">{{ leverFact(state?.right_lever) }}</dd>
            </div>
            <div class="fact">
              <dt>Throttle</dt>
              <dd data-testid="fact-throttle">{{ state ? `${Math.round(state.throttle * 100)} %` : 'unknown' }}</dd>
            </div>
            <div class="fact">
              <dt>Blade (PTO)</dt>
              <dd data-testid="fact-blade">{{ state ? (state.blade_engaged ? 'ENGAGED' : 'off') : 'unknown' }}</dd>
            </div>
            <div class="fact">
              <dt>Engine</dt>
              <dd data-testid="fact-engine">{{ engineText }}</dd>
            </div>
            <div class="fact">
              <dt>Motion</dt>
              <dd data-testid="fact-moving">{{ state ? (state.moving ? 'moving' : 'not moving') : 'unknown' }}</dd>
            </div>
            <div class="fact">
              <dt>Authorisation</dt>
              <dd data-testid="fact-authorised">{{ state ? (state.authorized ? 'authorised' : 'not authorised') : 'unknown' }}</dd>
            </div>
            <div class="fact">
              <dt>E-stop</dt>
              <dd data-testid="fact-estop">{{ state ? (state.emergency_stop_active ? 'LATCHED' : 'clear') : 'unknown' }}</dd>
            </div>
            <div class="fact">
              <dt>Platform</dt>
              <dd data-testid="fact-enabled">{{ state ? (state.enabled ? 'enabled in config' : 'DISABLED in config') : 'unknown' }}</dd>
            </div>
            <div class="fact">
              <dt>Link</dt>
              <dd data-testid="fact-link">{{ linkText }}</dd>
            </div>
          </dl>
          <NotAvailable
            v-if="state?.engine === 'running'"
            kind="not-fitted"
            what="Engine-run sensor"
            reason="No starter and no engine-run switch: software cannot crank. The mark comes from the INA3221 charging voltage once engine_running_voltage is measured."
            action="Look at the mower: the engine may have stalled or been stopped by hand."
            data-testid="engine-assumed"
          />
          <NotAvailable
            v-if="state && state.engine_kill_output === false"
            kind="not-wired"
            what="Engine-kill output"
            reason="Nothing can stop the engine from software."
            action="Stop the engine at the mower."
            data-testid="engine-kill-missing"
          />
          <div class="engine-mark">
            <p class="hint" data-testid="engine-detail">
              {{ engineDetail }}
            </p>
            <button
              type="button"
              class="btn"
              :disabled="busyKey === 'engineOff'"
              data-testid="engine-off"
              aria-describedby="engine-off-reason"
              @click="markEngineOff"
            >
              Mark engine off
            </button>
            <p id="engine-off-reason" class="hint">
              Records that the engine was stopped by hand. Software cannot crank it, so the
              mark is otherwise inferred from the charging voltage.
            </p>
            <p v-if="refusal.engineOff" class="refusal" role="alert" data-testid="refusal-engine-off">
              {{ refusal.engineOff }}
            </p>
          </div>
          <p v-if="state?.interlock_reason" class="last-refusal" data-testid="last-refusal">
            Last refusal by the mower: {{ state.interlock_reason }}
          </p>

          <div class="auth">
            <button
              type="button"
              class="btn"
              :class="state?.authorized ? 'btn-secondary' : 'btn-success'"
              :disabled="authDisabled !== null || busyKey === 'auth'"
              :aria-describedby="authDescribedBy"
              data-testid="authorise-toggle"
              @click="toggleAuthorise"
            >
              {{ state?.authorized ? 'Revoke authorisation' : 'Authorise' }}
            </button>
            <p id="auth-why" class="hint">
              {{ authDisabled ?? 'Authorising allows drive, throttle, blade and starting. An E-stop or Revoke removes it.' }}
            </p>
            <p
              v-if="refusal.auth"
              id="auth-refusal"
              class="refusal"
              role="alert"
              data-testid="refusal-auth"
            >
              {{ refusal.auth }}
            </p>
          </div>
        </div>
      </section>

      <!-- Drive -->
      <section class="card" aria-labelledby="drive-title">
        <div class="card-header head"><h3 id="drive-title">Drive levers</h3></div>
        <div class="card-body">
          <LeverSlider
            :model-value="cmd.left"
            label="Left lever"
            testid="left-lever-slider"
            :confirmed="state?.left_lever ?? null"
            :disabled="!!driveLock"
            :disabled-reason="driveLock"
            :refusal="refusal.left"
            @update:model-value="(v: number) => onMove('left', v)"
            @release="onRelease('left')"
            @neutral="onNeutral(['left'])"
          />
          <LeverSlider
            :model-value="cmd.right"
            label="Right lever"
            testid="right-lever-slider"
            :confirmed="state?.right_lever ?? null"
            :disabled="!!driveLock"
            :disabled-reason="driveLock"
            :refusal="refusal.right"
            @update:model-value="(v: number) => onMove('right', v)"
            @release="onRelease('right')"
            @neutral="onNeutral(['right'])"
          />

          <label class="spring">
            <input v-model="spring" type="checkbox" data-testid="spring-toggle">
            <span>
              <strong>Spring to neutral on release.</strong>
              A lever returns to neutral when you let go of it (finger, mouse button, or the arrow, Page, Home
              or End key that moved it) or leave it. Escape sends the focused lever to neutral.
            </span>
          </label>

          <button
            type="button"
            class="btn btn-warning neutral"
            :disabled="!!neutralLock"
            :aria-describedby="neutralLock ? 'neutral-why' : undefined"
            data-testid="neutral-both"
            @click="onNeutral(['left', 'right'], true)"
          >
            Both levers to neutral
          </button>
          <p v-if="neutralLock" id="neutral-why" class="hint">{{ neutralLock }}</p>
          <p
            v-if="refusal.neutral"
            class="refusal"
            role="alert"
            data-testid="refusal-neutral"
          >
            {{ refusal.neutral }}
          </p>
          <p class="hint">
            Commands are sent at most every {{ SEND_INTERVAL_S }} s, latest value only. Neutral goes out at once.
            Hold to run: a lever or the throttle stays in force only while you hold its slider (re-sent every
            {{ RESEND_S }} s); let go, close the page or lose the link and the mower returns it to neutral / idle
            within {{ HOLD_S }} s.
          </p>
        </div>
      </section>

      <!-- Throttle and blade -->
      <section class="card" aria-labelledby="engine-title">
        <div class="card-header head"><h3 id="engine-title">Throttle and blade</h3></div>
        <div class="card-body">
          <LeverSlider
            :model-value="cmd.throttle"
            label="Throttle"
            kind="throttle"
            testid="throttle-slider"
            :confirmed="state?.throttle ?? null"
            :disabled="!!driveLock"
            :disabled-reason="driveLock"
            :refusal="refusal.throttle"
            @update:model-value="(v: number) => onMove('throttle', v)"
            @release="onRelease('throttle')"
          />

          <div class="blade">
            <div class="blade-row">
              <span class="blade-label">Blade (PTO)</span>
              <span class="badge" :class="state?.blade_engaged ? 'badge-estop' : 'badge-off'" data-testid="blade-state">
                {{ state ? (state.blade_engaged ? 'ENGAGED' : 'OFF') : 'UNKNOWN' }}
              </span>
            </div>
            <button
              type="button"
              class="btn"
              :class="state?.blade_engaged ? 'btn-secondary' : 'btn-danger'"
              :disabled="bladeLock !== null || busyKey === 'blade'"
              :aria-describedby="bladeDescribedBy"
              data-testid="blade-toggle"
              @click="onBladeClick"
            >
              {{ state?.blade_engaged ? 'Disengage blade' : 'Engage blade…' }}
            </button>
            <p
              v-if="bladeLock"
              id="blade-why"
              class="hint"
              data-testid="blade-lock"
            >
              {{ bladeLock }}
            </p>
            <p v-else-if="!state?.blade_engaged" id="blade-why" class="hint">
              Engaging asks you to confirm that people, pets and obstacles are clear. Disengaging does not.
            </p>
            <p class="hint" data-testid="blade-hold-hint">
              A blade engaged here stays on only while this page is open, visible and connected. Otherwise the
              mower switches it off within {{ HOLD_S }} s.
            </p>
            <ul v-if="bladeBlockers.length && !state?.blade_engaged" class="why-list" data-testid="blade-blockers">
              <li v-for="row in bladeBlockers" :key="row.id">{{ row.short }}</li>
            </ul>
            <p
              v-if="refusal.blade"
              id="blade-refusal"
              class="refusal"
              role="alert"
              data-testid="refusal-blade"
            >
              {{ refusal.blade }}
            </p>
          </div>
          <AttestationControl :state="state" @attested="tractor.fetchState().catch(() => undefined)" />
        </div>
      </section>

      <!-- Interlocks and tilt -->
      <section class="card" aria-labelledby="interlocks-title">
        <div class="card-header head">
          <h3 id="interlocks-title">Interlocks</h3>
          <span class="badge" :class="interlockBadge.cls" data-testid="interlock-count">{{ interlockBadge.text }}</span>
        </div>
        <div class="card-body">
          <InterlockList :rows="rows" />
          <p v-if="state?.interlocks" class="hint" data-testid="interlocks-source">
            This is the mower's own list, read by the code that refuses commands. An inactive one is not working or
            is switched off in config, so it stops nothing.
          </p>
          <p v-else class="hint" data-testid="interlocks-source">
            The mower reports only its last refusal. This list is worked out here from the mower's state with the
            same rules, so every unmet interlock shows, not just the first.
          </p>
          <div class="tilt" data-testid="tilt">
            <h4>Tilt</h4>
            <dl class="facts">
              <div class="fact"><dt>Roll</dt><dd data-testid="tilt-roll">{{ degrees(tiltRoll) }}</dd></div>
              <div class="fact"><dt>Pitch</dt><dd data-testid="tilt-pitch">{{ degrees(tiltPitch) }}</dd></div>
              <div class="fact"><dt>Limit</dt><dd data-testid="tilt-limit">{{ tiltLimitText }}</dd></div>
              <div v-if="state?.tilt" class="fact">
                <dt>Source</dt>
                <dd data-testid="tilt-source">{{ state.tilt.source }}</dd>
              </div>
              <div v-if="state?.tilt_protection_active !== undefined" class="fact">
                <dt>Protection</dt>
                <dd data-testid="tilt-protection">{{ state.tilt_protection_active ? 'active' : 'NOT ACTIVE' }}</dd>
              </div>
            </dl>
            <p v-if="safety.error.value" class="hint">{{ safety.error.value }}</p>
          </div>
        </div>
      </section>

      <!-- GPS -->
      <section class="card" aria-labelledby="gps-title">
        <div class="card-header head"><h3 id="gps-title">GPS</h3></div>
        <div class="card-body">
          <dl class="facts">
            <div class="fact"><dt>Status</dt><dd>{{ gpsAccuracySummary }}</dd></div>
            <div class="fact"><dt>Latitude</dt><dd>{{ gpsLatitude ?? '—' }}</dd></div>
            <div class="fact"><dt>Longitude</dt><dd>{{ gpsLongitude ?? '—' }}</dd></div>
            <div class="fact"><dt>Satellites</dt><dd>{{ gpsSatellitesDisplay }}</dd></div>
            <div class="fact"><dt>HDOP</dt><dd>{{ gpsHdopDisplay }}</dd></div>
            <div class="fact"><dt>RTK</dt><dd>{{ gpsRtkStatus ?? '—' }}</dd></div>
          </dl>
          <PositionTrust :position="navPosition" />
        </div>
      </section>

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

      <!-- The USB stereo camera: the Hailo detector's camera -->
      <StereoCameraCard />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useTractorStore } from '@/stores/tractor'
import { useConfirmStore } from '@/stores/confirm'
import { useCameraFeed } from '@/composables/useCameraFeed'
import {
  HOLD_MS,
  RESEND_MS,
  SEND_INTERVAL_MS,
  createCommandSender,
  type Channel,
} from '@/composables/useCommandSender'
import { useBladeHold } from '@/composables/useBladeHold'
import { useSafetyChain } from '@/composables/useSafetyChain'
import { useWebSocket } from '@/services/websocket'
import { STALE_AFTER_MS, formatAge } from '@/utils/freshness'
import { failureMessage, failureText } from '@/utils/apiError'
import { deriveInterlocks, interlocksFromBackend, unmet } from '@/utils/tractorInterlocks'
import CameraFeedCard from '@/components/control/CameraFeedCard.vue'
import StereoCameraCard from '@/components/control/StereoCameraCard.vue'
import TiltWarning from '@/components/TiltWarning.vue'
import NotAvailable from '@/components/ui/NotAvailable.vue'
import PositionTrust from '@/components/ui/PositionTrust.vue'
import StopUnconfirmedBanner from '@/components/tractor/StopUnconfirmedBanner.vue'
import LeverSlider from '@/components/tractor/LeverSlider.vue'
import AttestationControl from '@/components/tractor/AttestationControl.vue'
import InterlockList from '@/components/tractor/InterlockList.vue'

const tractor = useTractorStore()
const confirm = useConfirmStore()
const safety = useSafetyChain()
const bladeHold = useBladeHold()

const state = computed(() => tractor.state)

// --- link ------------------------------------------------------------------
// Fresh means a tractor state (a WS tick or a REST read) arrived within 2 s.
// A dropped socket stops the ticks, so age alone covers it.
const nowMs = ref(Date.now())
const clock = setInterval(() => (nowMs.value = Date.now()), 500)
const linkAgeMs = computed(() => (tractor.lastSeenAt === null ? null : nowMs.value - tractor.lastSeenAt))
const linkStale = computed(() => linkAgeMs.value === null || linkAgeMs.value > STALE_AFTER_MS)
const linkAgeText = computed(() => (linkAgeMs.value === null ? 'no data yet' : `${formatAge(linkAgeMs.value)} old`))
const linkText = computed(() =>
  linkAgeMs.value === null ? 'no data' : linkStale.value ? `STALE, ${linkAgeText.value}` : `live, ${formatAge(linkAgeMs.value)}`
)

// --- what each control may do ---------------------------------------------
const configDisabled = computed(() => state.value?.enabled === false)
// The backend's own list wins whenever it sends one; the derived list is the fallback for a
// backend that does not (and for the moment before the first state arrives).
const rows = computed(() =>
  state.value?.interlocks
    ? interlocksFromBackend(state.value.interlocks)
    : deriveInterlocks(state.value, { tilt: safety.tilt.value, obstacle: safety.obstacle.value })
)
const unmetCount = computed(() => rows.value.filter((r) => r.ok === false).length)
const inactiveCount = computed(() => rows.value.filter((r) => r.inactive).length)
const interlockBadge = computed<{ text: string; cls: string }>(() => {
  if (unmetCount.value) return { text: `${unmetCount.value} NOT MET`, cls: 'badge-estop' }
  if (inactiveCount.value) return { text: `${inactiveCount.value} INACTIVE`, cls: 'badge-warn' }
  return { text: 'ALL MET', cls: 'badge-on' }
})
const bladeBlockers = computed(() => unmet(rows.value, 'blade'))

/** Locks on anything that can cause motion: drive, throttle, blade on. null: free. */
const driveLock = computed<string | null>(() => {
  if (!state.value) return 'No state from the mower yet.'
  if (configDisabled.value) return 'Disabled in config.'
  if (linkStale.value) return 'Telemetry is stale.'
  if (state.value.emergency_stop_active) return 'E-stop latched.'
  if (tractor.stopUnconfirmed) return 'Stop not confirmed.'
  if (!state.value.authorized) return 'Not authorised: press Authorise.'
  return null
})

/** Safe-direction commands are refused by the backend only when the platform is disabled. */
const neutralLock = computed<string | null>(() =>
  configDisabled.value ? 'Disabled in config/tractor.yaml. The backend refuses lever commands.' : null
)

const bladeLock = computed<string | null>(() => {
  if (!state.value) return 'No state from the mower yet.'
  if (configDisabled.value) return 'Disabled in config.'
  if (state.value.blade_engaged) return null // disengaging is always allowed
  return driveLock.value ?? (bladeBlockers.value[0] ? 'Blade cannot engage yet. See what is in the way below.' : null)
})

const authDisabled = computed<string | null>(() => {
  if (!state.value) return 'No state from the mower yet.'
  if (state.value.authorized) return null // revoking is always accepted
  if (configDisabled.value) return 'Disabled in config/tractor.yaml. The backend refuses to authorise.'
  // The backend accepts an authorise while the E-stop is latched (checked against it in SIM), and a
  // clear would then leave the controls live at once. Authorising comes after the clear, always.
  if (state.value.emergency_stop_active) return 'E-stop latched. Clear it first, then authorise.'
  return null
})

const authDescribedBy = computed(() => ['auth-why', refusal.auth ? 'auth-refusal' : null].filter(Boolean).join(' '))
const bladeDescribedBy = computed(() =>
  [bladeLock.value || !state.value?.blade_engaged ? 'blade-why' : null, refusal.blade ? 'blade-refusal' : null]
    .filter(Boolean)
    .join(' ') || undefined
)

// --- refusals, shown next to the control that caused them ------------------
type RefusalKey = 'auth' | 'left' | 'right' | 'throttle' | 'neutral' | 'blade' | 'engineOff'
const refusal = reactive<Record<RefusalKey, string | null>>({
  auth: null,
  left: null,
  right: null,
  throttle: null,
  neutral: null,
  blade: null,
  engineOff: null,
})
const busyKey = ref<RefusalKey | null>(null)

async function run(key: RefusalKey, label: string, fn: () => Promise<unknown>) {
  refusal[key] = null
  busyKey.value = key
  try {
    const result = (await fn()) as { status?: string; reason?: string } | undefined
    if (result?.status === 'rejected') refusal[key] = `${label} refused by the mower: ${result.reason}`
  } catch (error) {
    refusal[key] = failureMessage(error, label)
  } finally {
    busyKey.value = null
  }
}

const toggleAuthorise = () =>
  state.value?.authorized
    ? run('auth', 'Revoke', () => tractor.revoke())
    : run('auth', 'Authorise', () => tractor.authorize())

const markEngineOff = () => run('engineOff', 'Mark engine off', () => tractor.stopEngine())

/** Why the engine mark is what it is (the backend's sentence, or "not calibrated"). */
const engineDetail = computed(() => {
  const s = state.value
  if (!s) return 'No state from the mower yet.'
  const detail = s.engine_detail
  if (detail) return detail
  if (s.engine_running) return 'The charging voltage says the engine is running.'
  return 'No engine-running signal yet.'
})

async function onBladeClick() {
  if (state.value?.blade_engaged) return run('blade', 'Disengage blade', () => tractor.setBlade(false))
  const ok = await confirm.ask({
    title: 'Engage the blade?',
    message:
      'The blade will spin. Confirm that people, pets and obstacles are clear of the mower and the deck. You can disengage it at any time without a prompt.',
    confirmLabel: 'Engage blade',
    cancelLabel: 'Keep blade off',
    danger: true,
  })
  if (!ok) return
  return run('blade', 'Engage blade', async () => {
    const result = await tractor.setBlade(true)
    bladeHold.engaged(result)
    return result
  })
}

// --- levers and throttle ---------------------------------------------------
// The sliders show what the operator commanded. Values go out through ONE
// queue (see useCommandSender): coalesced under the backend's request-rate
// limit, serial so two lever writes never cross, neutral first and at once, and
// a held slider re-sent inside the mower's command deadman (hold to run).
const SEND_INTERVAL_S = (SEND_INTERVAL_MS / 1000).toFixed(2)
const RESEND_S = (RESEND_MS / 1000).toFixed(1)
const HOLD_S = (HOLD_MS / 1000).toFixed(0)

const cmd = reactive({ left: 0, right: 0, throttle: 0 })
const editing = reactive({ left: false, right: false, throttle: false })
const sending = ref(false)
let neutralAction = false

const SPRING_KEY = 'lb_lever_spring'
function readSpring(): boolean {
  try {
    return localStorage.getItem(SPRING_KEY) !== '0' // defaults ON
  } catch {
    return true
  }
}
const spring = ref(readSpring())
watch(spring, (on) => {
  try {
    localStorage.setItem(SPRING_KEY, on ? '1' : '0')
  } catch {
    /* storage unavailable: the choice lasts for this visit */
  }
})

function syncFromState(force = false) {
  const s = state.value
  if (!s) return
  if (force || !editing.left) cmd.left = s.left_lever
  if (force || !editing.right) cmd.right = s.right_lever
  if (force || !editing.throttle) cmd.throttle = s.throttle
}

function report(channel: Channel, message: string) {
  refusal[channel] = message
  if (neutralAction) refusal.neutral = message
}

const sender = createCommandSender({
  minIntervalMs: SEND_INTERVAL_MS,
  holding: (channel) => editing[channel],
  send: (channel, value, holdMs) =>
    channel === 'left'
      ? tractor.setLeftLever(value, holdMs)
      : channel === 'right'
        ? tractor.setRightLever(value, holdMs)
        : tractor.setThrottle(value, holdMs),
  onAccepted: (channel) => {
    refusal[channel] = null
  },
  onRejected: (channel, reason) => {
    report(channel, `Refused by the mower: ${reason}`)
    syncFromState(true) // show what the mower actually holds
  },
  onFailure: (channel, failure, willRetry) => {
    const label = channel === 'throttle' ? 'Throttle' : channel === 'left' ? 'Left lever' : 'Right lever'
    report(channel, failureText(failure, label) + (willRetry ? ' Retrying.' : ''))
    if (!willRetry) syncFromState(true)
  },
  onIdle: () => {
    sending.value = false
    neutralAction = false
    syncFromState()
  },
})

function onMove(channel: Channel, value: number) {
  cmd[channel] = value
  editing[channel] = true
  refusal[channel] = null
  if (channel !== 'throttle') refusal.neutral = null
  sending.value = true
  sender.set(channel, value)
}

function onRelease(channel: Channel) {
  editing[channel] = false
  if (channel !== 'throttle' && spring.value) return onNeutral([channel])
  // With a write still unanswered the report is older than the slider, which would jump back:
  // the sender's onIdle shows the mower's value once the answer is in.
  if (!sending.value) syncFromState()
}

function onNeutral(channels: Array<'left' | 'right'>, fromButton = false) {
  for (const ch of channels) {
    cmd[ch] = 0
    editing[ch] = false
    refusal[ch] = null
  }
  if (fromButton) refusal.neutral = null
  neutralAction = fromButton
  sending.value = true
  sender.neutral(channels)
}

// An E-stop (here or from the dock) already centres the levers and idles the
// throttle: forget anything still queued and show what the mower holds.
watch(
  () => state.value?.emergency_stop_active,
  (latched) => {
    if (!latched) return
    sender.dropPending()
    editing.left = editing.right = editing.throttle = false
    syncFromState(true)
  }
)

// Follow the mower while the operator is not holding a slider.
watch(
  () => [state.value?.left_lever, state.value?.right_lever, state.value?.throttle],
  () => {
    if (!sending.value) syncFromState()
  }
)

// --- display helpers ---------------------------------------------------------
function leverFact(v: number | undefined): string {
  if (v === undefined) return 'unknown'
  if (v > 0.05) return `forward ${v.toFixed(2)}`
  if (v < -0.05) return `reverse ${Math.abs(v).toFixed(2)}`
  return 'neutral'
}

const degrees = (v: number | null) => (v === null ? 'no reading' : `${v.toFixed(1)}°`)
// The backend's tilt block is what the cutoff itself sees: null when it has no reading, never 0.0.
// Without that block (an older backend) the safety chain's own roll and pitch stand in.
const tiltRoll = computed(() => (state.value?.tilt ? state.value.tilt.roll_deg : safety.roll.value))
const tiltPitch = computed(() => (state.value?.tilt ? state.value.tilt.pitch_deg : safety.pitch.value))
const tiltLimitText = computed(() => {
  const tilt = state.value?.tilt
  if (!tilt) return 'not reported by the backend'
  return tilt.limit_deg === null ? 'not loaded yet' : `${tilt.limit_deg.toFixed(0)}°`
})

const engineText = computed(() => {
  const s = state.value
  if (!s) return 'unknown'
  if (s.cranking || s.engine === 'starting' || s.engine_state === 'cranking') return 'cranking'
  if (s.engine === 'running' || s.engine_state === 'assumed_running') return 'assumed running, no engine switch'
  return 'off'
})

const statusBadge = computed<{ text: string; cls: string }>(() => {
  const s = state.value
  if (!s) return { text: 'UNKNOWN', cls: 'badge-off' }
  if (s.enabled === false) return { text: 'DISABLED', cls: 'badge-estop' }
  if (s.emergency_stop_active) return { text: 'E-STOP', cls: 'badge-estop' }
  if (s.engine === 'running' || s.cranking) return { text: s.authorized ? 'AUTHORISED' : 'ENGINE ON', cls: 'badge-on' }
  return { text: 'ENGINE OFF', cls: 'badge-off' }
})

// --- GPS ---------------------------------------------------------------------
// telemetry.navigation is generic Pi-GPS telemetry, already flowing regardless
// of drivetrain. ponytail: the same ~25 lines as DashboardView's
// gpsHdopDisplay/gpsSatellitesDisplay/gpsAccuracySummary, duplicated here;
// extract if a third consumer appears.
const gpsLatitude = ref<string | null>(null)
const gpsLongitude = ref<string | null>(null)
const gpsAccuracy = ref<number | null>(null)
const gpsHdop = ref<number | null>(null)
const gpsSatellites = ref<number | null>(null)
const gpsRtkStatus = ref<string | null>(null)
// The whole position block, for the fix-freshness and heading read-out (PositionTrust).
const navPosition = ref<Record<string, unknown> | null>(null)

const hasGpsFix = computed(() => gpsLatitude.value !== null && gpsLongitude.value !== null)
const gpsHdopDisplay = computed(() => (gpsHdop.value === null ? '--' : gpsHdop.value.toFixed(2)))
const gpsSatellitesDisplay = computed(() => (gpsSatellites.value === null ? '--' : gpsSatellites.value.toString()))
const gpsAccuracySummary = computed(() => {
  if (!hasGpsFix.value) return 'NO SIGNAL'
  if (gpsAccuracy.value === null) return 'SIGNAL ACQUIRED'
  return `Accuracy ±${gpsAccuracy.value.toFixed(2)} m`
})

function applyNavigation(data: any) {
  navPosition.value = data?.position && typeof data.position === 'object' ? data.position : null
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
  // One REST read for a fast first paint; the store's WS subscription (wired at
  // store creation) drives everything after.
  await tractor.fetchState().catch(() => undefined)
  syncFromState(true)

  await connect()
  subscribe('telemetry.navigation', applyNavigation)
  startCameraFeed(true).catch(() => {
    /* errors surfaced via cameraError */
  })
})

onBeforeUnmount(() => {
  // Ordinary writes stop here. A slider the operator was still holding emits its
  // own `release` as it unmounts, and with spring-to-neutral on that sends neutral
  // (the sender still takes neutral after dispose). Nothing is commanded from
  // here otherwise: `cmd` mirrors the mower, so leaving the page while a mission
  // drives the levers must not send them anywhere.
  sender.dispose()
  clearInterval(clock)
  unsubscribe('telemetry.navigation')
  stopCameraFeed()
})
</script>

<style scoped>
.tractor-view { padding: 0; min-width: 0; }
.stop-banner { margin-bottom: var(--space-md); }
.page-header { margin-bottom: var(--space-md); }
.page-header h1 { margin-bottom: var(--space-xs); }
.page-header p { margin: 0; }
.tractor-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
  gap: var(--space-md);
  align-items: start;
}
.tractor-grid > * { margin-bottom: 0; min-width: 0; }
.head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-sm); flex-wrap: wrap; }
.head h3 { margin: 0; font-size: var(--text-heading); color: var(--accent-green); }

.banner {
  margin-bottom: var(--space-md);
  padding: var(--space-md);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  background: var(--surface-1);
  color: var(--text);
  overflow-wrap: anywhere;
}
.banner--fault { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.12); }
.banner--warn { border-color: var(--warning); background: rgb(var(--amber-rgb) / 0.12); }
.banner code { font-family: var(--font-mono); font-size: 0.9em; }

.facts { display: flex; flex-direction: column; gap: var(--space-xs); margin: 0 0 var(--space-md); }
/* The machine picture is read at a glance: label over value, two to a row. */
.facts--grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-sm) var(--space-md); }
.facts--grid .fact { flex-direction: column; align-items: flex-start; gap: 0; }
.facts--grid .fact dd { text-align: left; }
.facts--grid .fact dt { font-size: var(--text-small); }
.fact { display: flex; justify-content: space-between; gap: var(--space-md); align-items: baseline; }
.fact dt { color: var(--text-muted); }
.fact dd { margin: 0; font-weight: 600; text-align: right; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.hint { color: var(--text-muted); font-size: var(--text-label); margin: var(--space-sm) 0; }
.last-refusal { margin: var(--space-sm) 0; padding: var(--space-sm) var(--space-md); border: 1px solid var(--warning); border-radius: var(--radius-sm); font-size: var(--text-label); overflow-wrap: anywhere; }
.refusal { margin: var(--space-sm) 0; padding: var(--space-sm) var(--space-md); border: 1px solid var(--danger); border-radius: var(--radius-sm); background: rgb(var(--danger-rgb) / 0.12); font-size: var(--text-label); overflow-wrap: anywhere; }
.why-list { margin: var(--space-sm) 0 0; padding-left: var(--space-lg); color: var(--text); font-size: var(--text-label); }

.badge { padding: 0.25rem 0.6rem; border-radius: var(--radius-sm); font-size: 0.75rem; font-weight: 700; white-space: nowrap; }
.badge-on { background: rgb(var(--mint-rgb) / 0.2); color: var(--accent-green); border: 1px solid var(--accent-green); }
.badge-off { background: var(--surface-2); color: var(--text-muted); border: 1px solid var(--border-strong); }
.badge-estop { background: rgb(var(--danger-rgb) / 0.2); color: var(--status-fault-text); border: 1px solid var(--danger); }
.badge-warn { background: rgb(var(--amber-rgb) / 0.2); color: var(--warning); border: 1px dashed var(--warning); }
.tilt-top { margin-bottom: var(--space-md); }

.auth { padding-top: var(--space-sm); border-top: 1px solid var(--border-strong); }
.auth .btn { width: 100%; }
.spring {
  display: flex;
  gap: var(--space-sm);
  align-items: flex-start;
  margin: var(--space-md) 0;
  font-size: var(--text-label);
  color: var(--text);
  min-height: var(--touch-min);
}
.spring input { width: 24px; height: 24px; margin-top: 2px; flex: none; accent-color: var(--accent-green); }
.neutral { width: 100%; min-height: 56px; font-weight: 700; }
.blade { margin-top: var(--space-md); padding-top: var(--space-md); border-top: 1px solid var(--border-strong); }
.blade-row { display: flex; justify-content: space-between; align-items: center; gap: var(--space-sm); margin-bottom: var(--space-sm); }
.blade-label { font-weight: 600; }
.blade .btn { width: 100%; }
.tilt { margin-top: var(--space-md); padding-top: var(--space-md); border-top: 1px solid var(--border-strong); }
.tilt h4 { font-size: var(--text-body); margin-bottom: var(--space-sm); }
@media (max-width: 480px) {
  .banner { padding: var(--space-sm) var(--space-md); }
  .auth .btn, .neutral, .blade .btn { margin-bottom: 0; }
}
</style>
