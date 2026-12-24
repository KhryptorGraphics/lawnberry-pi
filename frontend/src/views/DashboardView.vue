<template>
  <div class="dashboard retro-dashboard">
    <!-- Retro Header -->
    <div class="retro-header">
      <div class="header-glow" />
      <h1 class="retro-title">SYSTEM DASHBOARD</h1>
      <p class="retro-subtitle">REAL-TIME MONITORING & CONTROL INTERFACE</p>
      <div class="data-stream">{{ dataStreamText }}</div>
    </div>

    <div class="dashboard-grid">
      <!-- System Status -->
      <StatusCard
        :system-status-class="systemStatusClass"
        :uptime="uptime"
        :connection-status-class="connectionStatusClass"
        :connection-status="connectionStatus"
        :system-status="systemStatus"
        :current-mode="shownMode"
        :progress="progress"
        :hold="runHold"
      />

      <!-- Power / Battery (mower) or Engine (tractor) — platform flag defaults
           toward the majority-case mower while unresolved; cosmetic, not
           safety-relevant (see useSystemStore.platform). -->
      <EngineCard
        v-if="platform === 'tractor'"
        :engine="tractorEngine"
        :emergency-stop-active="tractorEmergencyStopActive"
        :moving="tractorMoving"
        :engine-kill-output="tractorKillOutput"
      />
      <PowerCard
        v-else
        :reading="batteryReading"
        :battery-level-display="batteryLevelDisplay"
        :battery-voltage-display="batteryVoltageDisplay"
        :battery-current-display="batteryCurrentDisplay"
        :battery-power-display="batteryPowerDisplay"
        :battery-charge-state-display="batteryChargeStateDisplay"
      />

      <!-- Speed -->
      <SpeedCard
        :speed-display="speedDisplay"
        :speed-unit="speedUnit"
        :speed-trend-class="speedTrendClass"
        :speed-trend="speedTrend"
      />

      <!-- GPS Metrics -->
      <GpsCard
        :gps-status="gpsStatus"
        :gps-latitude="gpsLatitude"
        :gps-longitude="gpsLongitude"
        :gps-accuracy-summary="gpsAccuracySummary"
        :gps-satellites-display="gpsSatellitesDisplay"
        :gps-hdop-display="gpsHdopDisplay"
        :gps-rtk-status="gpsRtkStatus"
      />

      <!-- Environmental Sensors -->
      <EnvironmentalCard
        :temperature-display="temperatureDisplay"
        :temperature-unit="temperatureUnit"
        :temp-status-class="tempStatusClass"
        :temp-status="tempStatus"
        :humidity-display="humidityDisplay"
        :pressure-display="pressureDisplay"
        :pressure-unit="pressureUnit"
        :altitude-display="altitudeDisplay"
        :altitude-unit="altitudeUnit"
        :environmental-source-label="environmentalSourceLabel"
      />

      <!-- ToF Sensors -->
      <ToFCard
        :tof-left="tofLeft"
        :tof-right="tofRight"
        :tof-left-display="tofLeftDisplay"
        :tof-right-display="tofRightDisplay"
        :tof-unit="tofUnit"
        :tof-status-class="tofStatusClass"
        :format-tof-status="formatTofStatus"
      />
    </div>

    <!-- IMU Calibration -->
    <CalibrationCard
      :calibration-status-class="calibrationStatusClass"
      :imu-calibration-label="imuCalibrationLabel"
      :imu-calibration-score="imuCalibrationScore"
      :last-calibration-summary="lastCalibrationSummary"
      :imu-calibrating="imuCalibrating"
      :imu-supported="imuSupported"
      :calibration-error="calibrationError"
      :last-calibration="lastCalibration"
      @calibrate="runImuCalibration"
    />

    <!-- Event Log -->
    <EventsCard :recent-events="recentEvents" :format-time="formatTime" />
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted, watch } from 'vue'
import { storeToRefs } from 'pinia'
import { systemApi, telemetryApi, weatherApi, maintenanceApi } from '@/services/api'
import { useWebSocket } from '@/services/websocket'
import type { ObstacleHold } from '@/types/control'
import { usePreferencesStore } from '@/stores/preferences'
import { useSystemStore } from '@/stores/system'
import { usePowerStore } from '@/stores/power'
import { powerChannelView } from '@/utils/controllerView'
import PowerCard, { type BatteryReading } from '@/components/dashboard/PowerCard.vue'
import EngineCard from '@/components/dashboard/EngineCard.vue'
import StatusCard from '@/components/dashboard/StatusCard.vue'
import SpeedCard from '@/components/dashboard/SpeedCard.vue'
import GpsCard from '@/components/dashboard/GpsCard.vue'
import EnvironmentalCard from '@/components/dashboard/EnvironmentalCard.vue'
import ToFCard from '@/components/dashboard/ToFCard.vue'
import CalibrationCard from '@/components/dashboard/CalibrationCard.vue'
import EventsCard from '@/components/dashboard/EventsCard.vue'

interface TofState {
  distance: number | null
  status: string | null
  signal: number | null
}

interface ImuCalibrationResult {
  status: string
  calibration_status?: string | null
  calibration_score: number
  timestamp: string
  started_at?: string | null
  notes?: string | null
  steps: Array<Record<string, any>>
}

const { connected, connect, subscribe, unsubscribe, setCadence, dispatchTestMessage } = useWebSocket()

const systemStore = useSystemStore()
const platform = computed(() => systemStore.platform)

// Loading and UI state
const dataStreamText = ref('>>> INITIALIZING SYSTEM CONNECTION...')

// Tractor platform telemetry (engine/moving only — see EngineCard.vue)
const tractorEngine = ref<'off' | 'starting' | 'running'>('off')
const tractorEmergencyStopActive = ref(false)
const tractorMoving = ref(false)
const tractorKillOutput = ref<boolean | undefined>(undefined)

// Preferences
const preferences = usePreferencesStore()
preferences.ensureInitialized()
const { unitSystem } = storeToRefs(preferences)

// Core system state
const currentMode = ref('IDLE')
const progress = ref(0)
const runHold = ref<ObstacleHold | null>(null)
// jobs.progress speaks of missions only: a held return or AI run must not read IDLE.
const shownMode = computed(() =>
  runHold.value && !currentMode.value.startsWith('RUNNING') ? 'RUNNING' : currentMode.value
)
const uptime = ref('0h 0m')
const systemStatus = ref('Unknown')
const connectionStatus = ref('Disconnected')

// Telemetry data
const gpsLatitude = ref<string | null>(null)
const gpsLongitude = ref<string | null>(null)
const gpsStatus = ref('NO SIGNAL')
const gpsAccuracy = ref<number | null>(null)
const gpsHdop = ref<number | null>(null)
const gpsSatellites = ref<number | null>(null)
const gpsRtkStatus = ref<string | null>(null)

// null is "no reading", never 0: the backend reports 0.0 V and 0.0 % when it has none.
const batteryLevel = ref<number | null>(null)
const batteryVoltage = ref<number | null>(null)
// telemetry.power says the last INA3221 read failed and these are the last good numbers
// (06-backend-state-additions.md section 7). null: not said.
const batteryHeld = ref<boolean | null>(null)
const batteryHeldAgeS = ref<number | null>(null)
const batteryCurrent = ref<number | null>(null)
const batteryPower = ref<number | null>(null)
const batteryChargeState = ref<string | null>(null)
const speed = ref(0)
const speedTrend = ref(0)

const temperature = ref<number | null>(null)
const humidity = ref<number | null>(null)
const pressure = ref<number | null>(null)
const altitude = ref<number | null>(null)
const environmentalSource = ref<'hardware' | 'weather' | 'unknown'>('unknown')

const tofLeft = ref<TofState>({ distance: null, status: null, signal: null })
const tofRight = ref<TofState>({ distance: null, status: null, signal: null })

const imuCalibrationScore = ref(0)
const imuCalibrationStatus = ref<string>('unknown')
const imuCalibrating = ref(false)
const lastCalibration = ref<ImuCalibrationResult | null>(null)
const calibrationError = ref<string | null>(null)
const imuSupported = ref(true)
let calibrationPollHandle: number | null = null

// Event log
const recentEvents = ref<
  { id: number; timestamp: Date; message: string; level: 'info' | 'success' | 'warning' | 'error' }[]
>([])

// Computed properties for styling and display
const systemStatusClass = computed(() => {
  switch (systemStatus.value.toLowerCase()) {
    case 'active':
    case 'running':
      return 'status-active'
    case 'warning':
    case 'caution':
      return 'status-warning'
    case 'error':
    case 'critical':
      return 'status-error'
    default:
      return 'status-unknown'
  }
})

const connectionStatusClass = computed(() => {
  switch (connectionStatus.value.toLowerCase()) {
    case 'connected':
    case 'online':
      return 'status-active'
    case 'connecting':
      return 'status-warning'
    default:
      return 'status-error'
  }
})

const hasGpsFix = computed(() => gpsLatitude.value !== null && gpsLongitude.value !== null)

const gpsAccuracyUnit = computed(() => unitSystem.value === 'imperial' ? 'ft' : 'm')

const gpsAccuracyDisplay = computed(() => {
  if (gpsAccuracy.value === null) return '--'
  const base = unitSystem.value === 'imperial' ? gpsAccuracy.value * 3.28084 : gpsAccuracy.value
  return base >= 100 ? base.toFixed(0) : base.toFixed(2)
})

const gpsHdopDisplay = computed(() => {
  if (gpsHdop.value === null) return '--'
  return gpsHdop.value.toFixed(2)
})

const gpsSatellitesDisplay = computed(() => {
  if (gpsSatellites.value === null) return '--'
  return gpsSatellites.value.toString()
})

const gpsAccuracySummary = computed(() => {
  if (!hasGpsFix.value) return 'NO SIGNAL'
  if (gpsAccuracy.value === null) return 'SIGNAL ACQUIRED'
  return `Accuracy ±${gpsAccuracyDisplay.value} ${gpsAccuracyUnit.value}`
})

const batteryLevelDisplay = computed(() => (batteryLevel.value === null ? '--' : batteryLevel.value.toFixed(1)))
const batteryVoltageDisplay = computed(() => (batteryVoltage.value === null ? '--' : batteryVoltage.value.toFixed(1)))
const batteryCurrentDisplay = computed(() => {
  if (batteryCurrent.value === null || Number.isNaN(batteryCurrent.value)) return '--'
  const val = batteryCurrent.value
  return Math.abs(val) >= 10 ? val.toFixed(0) : val.toFixed(2)
})
const batteryPowerDisplay = computed(() => {
  if (batteryPower.value === null || Number.isNaN(batteryPower.value)) return '--'
  const val = batteryPower.value
  return Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(1)
})
const batteryChargeStateDisplay = computed(() => batteryChargeState.value ? batteryChargeState.value.toUpperCase() : 'UNKNOWN')

// --- what the battery card may claim about its own reading ---------------------
// GET /power/channels says whether channel 3 is measured, simulated or unavailable,
// and how old the last read is. The numbers still come from the telemetry feeds.
const power = usePowerStore()
const batteryReading = computed<BatteryReading>(() => {
  const channel = power.battery
  const haveNumbers = batteryVoltage.value !== null
  if (channel?.state === 'unavailable') {
    return {
      available: false,
      tone: 'unknown',
      text: 'Unavailable',
      held: false,
      detail: channel.detail ?? 'The power sensor reported no reading and gave no reason.',
    }
  }
  if (channel && (channel.state === 'real' || channel.state === 'simulated')) {
    if (!haveNumbers) {
      return {
        available: false,
        tone: 'unknown',
        text: 'No data',
        held: false,
        detail: 'The power sensor reports a reading, but none has reached this page yet.',
      }
    }
    const view = powerChannelView(channel, power.receivedAgeS ?? 0, power.data?.simulated === true)
    const held = view.stale || batteryHeld.value === true
    const age = batteryHeldAgeS.value ?? view.ageS
    return {
      available: true,
      tone: held && view.tone === 'ok' ? 'warn' : view.tone,
      text: held && view.tone === 'ok' ? 'Held' : view.text,
      held,
      detail: held ? `Held last reading, ${age === null ? 'age unknown' : `${age.toFixed(0)} s old`}. The last power read failed or stopped; it is not live.` : null,
    }
  }
  // Channel status not known: not loaded yet, or the request failed.
  if (!haveNumbers) {
    return {
      available: false,
      tone: 'unknown',
      text: 'No data',
      held: false,
      detail: power.error ? power.error.text : 'Waiting for the first power reading.',
    }
  }
  return {
    available: true,
    tone: 'unknown',
    text: 'Status unknown',
    held: false,
    detail: power.error ? `Could not confirm this reading is live. ${power.error.text}` : 'Not yet confirmed as live.',
  }
})

// The battery card is not shown on the tractor platform; do not poll for it there.
let stopPowerWatch: (() => void) | null = null
watch(
  () => platform.value !== 'tractor',
  (needed) => {
    if (needed && !stopPowerWatch) stopPowerWatch = power.watch()
    if (!needed && stopPowerWatch) {
      stopPowerWatch()
      stopPowerWatch = null
    }
  },
  { immediate: true }
)
onUnmounted(() => {
  stopPowerWatch?.()
  stopPowerWatch = null
})

const speedTrendClass = computed(() => (speedTrend.value > 0 ? 'trend-up' : speedTrend.value < 0 ? 'trend-down' : 'trend-stable'))

const speedDisplay = computed(() => {
  const value = speed.value || 0
  const converted = unitSystem.value === 'imperial' ? value * 2.23694 : value
  return converted.toFixed(1)
})

const speedUnit = computed(() => (unitSystem.value === 'imperial' ? 'mph' : 'm/s'))

const temperatureDisplay = computed(() => {
  if (temperature.value === null) return '--'
  const converted = unitSystem.value === 'imperial' ? (temperature.value * 9) / 5 + 32 : temperature.value
  return converted.toFixed(1)
})

const temperatureUnit = computed(() => (unitSystem.value === 'imperial' ? '°F' : '°C'))

const tempStatus = computed(() => {
  if (temperature.value === null) return 'UNKNOWN'
  if (temperature.value > 40) return 'CRITICAL'
  if (temperature.value > 30) return 'WARNING'
  return 'NORMAL'
})

const tempStatusClass = computed(() => {
  if (temperature.value === null) return 'status-unknown'
  if (temperature.value > 40) return 'status-error'
  if (temperature.value > 30) return 'status-warning'
  return 'status-active'
})

const humidityDisplay = computed(() => (humidity.value === null ? '--' : humidity.value.toFixed(1)))

const pressureDisplay = computed(() => {
  if (pressure.value === null) return '--'
  if (unitSystem.value === 'imperial') {
    const inHg = pressure.value * 0.0295299831
    return inHg.toFixed(2)
  }
  return pressure.value.toFixed(1)
})

const pressureUnit = computed(() => (unitSystem.value === 'imperial' ? 'inHg' : 'hPa'))

const altitudeDisplay = computed(() => {
  if (altitude.value === null) return '--'
  const converted = unitSystem.value === 'imperial' ? altitude.value * 3.28084 : altitude.value
  return converted.toFixed(1)
})

const altitudeUnit = computed(() => (unitSystem.value === 'imperial' ? 'ft' : 'm'))

const environmentalSourceLabel = computed(() => {
  switch (environmentalSource.value) {
    case 'hardware':
      return 'Hardware'
    case 'weather':
      return 'Weather service'
    default:
      return 'Unknown'
  }
})

const tofUnit = computed(() => (unitSystem.value === 'imperial' ? 'in' : 'cm'))

const formatTofDistance = (distanceMm: number | null) => {
  if (distanceMm === null) return '--'
  if (unitSystem.value === 'imperial') {
    return (distanceMm / 25.4).toFixed(1)
  }
  return (distanceMm / 10).toFixed(1)
}

const tofLeftDisplay = computed(() => formatTofDistance(tofLeft.value.distance))
const tofRightDisplay = computed(() => formatTofDistance(tofRight.value.distance))

const formatTofStatus = (status: string | null) => {
  if (!status) return 'UNKNOWN'
  return status.replace(/_/g, ' ').toUpperCase()
}

const tofStatusClass = (status: string | null) => {
  if (!status) return 'status-unknown'
  const norm = status.toLowerCase()
  if (['valid', 'ok', 'good'].includes(norm)) return 'status-active'
  if (['wrap_around', 'warning', 'calibrating'].includes(norm)) return 'status-warning'
  return 'status-error'
}

const imuCalibrationLabel = computed(() => {
  if (!imuSupported.value) return 'NOT SUPPORTED'
  if (imuCalibrating.value) return 'Calibrating…'
  if (imuCalibrationStatus.value) return imuCalibrationStatus.value.replace(/_/g, ' ').toUpperCase()
  return 'UNKNOWN'
})

const calibrationStatusClass = computed(() => {
  if (!imuSupported.value) return 'status-unknown'
  if (imuCalibrating.value) return 'status-warning'
  if (imuCalibrationScore.value >= 2) return 'status-active'
  if (imuCalibrationScore.value === 0) return 'status-error'
  return 'status-warning'
})

const lastCalibrationSummary = computed(() => {
  if (!imuSupported.value) return 'Unavailable'
  if (!lastCalibration.value) return 'Never'
  try {
    return new Date(lastCalibration.value.timestamp).toLocaleString()
  } catch (error) {
    return lastCalibration.value.timestamp
  }
})

const coerceFiniteNumber = (value: unknown): number | undefined => {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return value
  }
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (trimmed.length === 0) return undefined
    const parsed = Number(trimmed)
    if (Number.isFinite(parsed)) {
      return parsed
    }
  }
  return undefined
}

const estimateBatteryFromVoltage = (voltage: unknown): number | null => {
  if (typeof voltage !== 'number' || Number.isNaN(voltage)) {
    return null
  }
  const minV = 11.5
  const maxV = 13.0
  if (voltage <= minV) return 0.0
  if (voltage >= maxV) return 100.0
  const pct = ((voltage - minV) / (maxV - minV)) * 100.0
  return Number.isFinite(pct) ? Number(pct.toFixed(1)) : null
}

// The two shapes the backend sends, nothing else (websocket_hub.py
// `telemetry.power`, api/dashboard.py `/dashboard/telemetry`):
//   battery: { percentage, voltage, current, power, charging_state }
//   power:   { battery_voltage, battery_current, battery_power, timestamp }
// The INA3221 reads the battery on channel 3; no other channel, and no solar or
// charger figure, is reported.
const applyBatteryMetrics = (payload: any) => {
  if (payload === null || typeof payload !== 'object') return
  const battery = payload.battery
  const power = payload.power
  const percentCandidates = [battery?.percentage]
  const voltageCandidates = [battery?.voltage, power?.battery_voltage]
  const currentCandidates = [battery?.current, power?.battery_current]
  const powerCandidates = [battery?.power, power?.battery_power]
  const chargeStateCandidates = [battery?.charging_state]

  let percent = percentCandidates
    .map((value) => coerceFiniteNumber(value))
    .find((value) => value !== undefined)
  // The INA3221 sits on the battery, so a bus voltage of 0 V (or less) is "no reading",
  // which the backend writes as 0.0 when the sensor has not answered. Not a flat battery.
  const voltage = voltageCandidates
    .map((value) => coerceFiniteNumber(value))
    .find((value) => value !== undefined && value > 0)
  const cur = currentCandidates
    .map((value) => coerceFiniteNumber(value))
    .find((value) => value !== undefined)
  const pwr = powerCandidates
    .map((value) => coerceFiniteNumber(value))
    .find((value) => value !== undefined)
  const chg = chargeStateCandidates
    .map((v) => (typeof v === 'string' ? v : null))
    .find((v) => v !== undefined && v !== null) as string | undefined
  if (typeof battery?.stale === 'boolean') batteryHeld.value = battery.stale
  const heldAge = coerceFiniteNumber(battery?.age_s ?? power?.age_s)
  if (heldAge !== undefined) batteryHeldAgeS.value = heldAge
  if (voltage === undefined) percent = undefined // a percentage with no voltage behind it is the zero fill
  if ((percent === undefined || percent === null) && voltage !== undefined) {
    const estimated = estimateBatteryFromVoltage(voltage)
    if (estimated !== null) {
      percent = estimated
    }
  }
  if (typeof percent === 'number' && !Number.isNaN(percent)) {
    const normalizedPercent = Number(percent.toFixed(1))
    batteryLevel.value = Math.max(0, Math.min(100, normalizedPercent))
  }
  if (typeof voltage === 'number' && !Number.isNaN(voltage)) {
    batteryVoltage.value = voltage
  } else if (battery || power) {
    // The backend says there is no voltage now: the last one must not stand there as live.
    batteryVoltage.value = batteryLevel.value = batteryPower.value = null
  }

  if (typeof cur === 'number' && !Number.isNaN(cur)) {
    batteryCurrent.value = cur
  }
  if (typeof pwr === 'number' && !Number.isNaN(pwr)) {
    batteryPower.value = pwr
  } else if (typeof voltage === 'number' && typeof cur === 'number') {
    batteryPower.value = voltage * cur
  }
  if (typeof chg === 'string') {
    batteryChargeState.value = chg
  } else if (typeof cur === 'number') {
    batteryChargeState.value = cur > 0.05 ? 'charging' : cur < -0.05 ? 'discharging' : 'idle'
  }
}

const coerceTofReading = (reading: any): TofState => {
  if (typeof reading === 'number') {
    return Number.isFinite(reading)
      ? { distance: reading, status: null, signal: null }
      : { distance: null, status: null, signal: null }
  }
  if (typeof reading === 'string') {
    const numeric = coerceFiniteNumber(reading)
    return numeric !== undefined
      ? { distance: numeric, status: null, signal: null }
      : { distance: null, status: reading, signal: null }
  }
  if (!reading || typeof reading !== 'object') {
    return { distance: null, status: null, signal: null }
  }
  const distanceCandidates = [
    reading.distance_mm,
    reading.distance,
    reading.range,
    reading.measurement_mm,
    reading.measurement,
    reading.distance_mm_estimate,
  ]
  const distance = distanceCandidates
    .map((value) => coerceFiniteNumber(value))
    .find((value) => value !== undefined)

  const status = reading.range_status ?? reading.status ?? reading.state ?? reading.quality ?? null
  const signalCandidates = [
    reading.signal_strength,
    reading.signal_rate,
    reading.signal,
    reading.signal_strength_raw,
  ]
  const signal = signalCandidates
    .map((value) => coerceFiniteNumber(value))
    .find((value) => value !== undefined)
  return {
    distance: distance ?? null,
    status,
    signal: signal ?? null
  }
}

const applyTofMetrics = (payload: any) => {
  if (!payload) {
    tofLeft.value = coerceTofReading(null)
    tofRight.value = coerceTofReading(null)
    return
  }

  let source = payload
  if (Array.isArray(source)) {
    source = source[0] ?? {}
  }
  if (source.tof) {
    source = source.tof
  }

  const leftSrc =
    source.left ??
    source.tof_left ??
    source.left_sensor ??
    source.front_left ??
    source.left_reading ??
    source.left_distance_mm ??
    source.left_distance ??
    source.distance_left ??
    null

  const rightSrc =
    source.right ??
    source.tof_right ??
    source.right_sensor ??
    source.front_right ??
    source.right_reading ??
    source.right_distance_mm ??
    source.right_distance ??
    source.distance_right ??
    null

  if (leftSrc == null && rightSrc == null) {
    const shared =
      source.distance_mm ??
      source.distance ??
      source.range ??
      source.measurement_mm ??
      source.measurement ??
      null
    tofLeft.value = coerceTofReading(shared)
    tofRight.value = coerceTofReading(shared)
    return
  }

  tofLeft.value = coerceTofReading(leftSrc)
  tofRight.value = coerceTofReading(rightSrc)
}

// A hold is not left up without the socket that would take it down: the mower may drive on.
watch(connected, (on) => {
  if (!on) runHold.value = null
})

watch(unitSystem, () => {
  if (hasGpsFix.value) {
    gpsStatus.value = gpsAccuracySummary.value
  }
})

// Utility methods
const formatTime = (timestamp: Date) => {
  return timestamp.toLocaleTimeString('en-US', { hour12: false })
}

const addLogEntry = (message: string, level: 'info' | 'success' | 'warning' | 'error') => {
  recentEvents.value.unshift({
    id: Date.now() + Math.random(),
    timestamp: new Date(),
    message,
    level
  })
  // Keep only last 10 entries
  if (recentEvents.value.length > 10) {
    recentEvents.value = recentEvents.value.slice(0, 10)
  }
}

const loadUnitPreference = async () => {
  try {
    await preferences.syncWithServer()
  } catch (error) {
    console.error('Failed to load unit preference:', error)
  }
}

const applyCalibrationResult = (result: ImuCalibrationResult) => {
  lastCalibration.value = result
  imuCalibrationStatus.value = result.calibration_status ?? result.status
  imuCalibrationScore.value = typeof result.calibration_score === 'number' ? result.calibration_score : 0
}

const stopCalibrationPolling = () => {
  if (calibrationPollHandle !== null) {
    window.clearInterval(calibrationPollHandle)
    calibrationPollHandle = null
  }
}


const handleImuUnsupported = () => {
  if (!imuSupported.value) return
  imuSupported.value = false
  imuCalibrating.value = false
  stopCalibrationPolling()
  imuCalibrationStatus.value = 'not_supported'
  imuCalibrationScore.value = 0
  lastCalibration.value = null
  calibrationError.value = null
  addLogEntry('IMU calibration not supported on this hardware.', 'warning')
}

const refreshCalibrationStatus = async () => {
  try {
    const status = await maintenanceApi.getImuCalibrationStatus()
    imuSupported.value = true
    calibrationError.value = null
    imuCalibrating.value = Boolean(status.in_progress)
    if (status.last_result) {
      applyCalibrationResult(status.last_result)
    }
    if (status.in_progress) {
      if (calibrationPollHandle === null) {
        calibrationPollHandle = window.setInterval(refreshCalibrationStatus, 2000)
      }
    } else {
      stopCalibrationPolling()
    }
  } catch (error) {
    const responseStatus = (error as any)?.response?.status
    if (responseStatus === 404) {
      handleImuUnsupported()
      return
    }
    console.error('Failed to fetch calibration status:', error)
  }
}

const runImuCalibration = async () => {
  if (imuCalibrating.value) return
  if (!imuSupported.value) {
    addLogEntry('IMU calibration requested but hardware reports it is unsupported.', 'warning')
    calibrationError.value = null
    return
  }
  imuCalibrating.value = true
  calibrationError.value = null
  addLogEntry('Starting IMU calibration routine…', 'info')
  if (calibrationPollHandle === null) {
    calibrationPollHandle = window.setInterval(refreshCalibrationStatus, 2000)
  }
  try {
    const result = await maintenanceApi.runImuCalibration()
    applyCalibrationResult(result)
    const level = result.calibration_score >= 2 ? 'success' : 'warning'
    const message = result.calibration_score >= 2
      ? 'IMU calibration completed successfully'
      : 'IMU calibration incomplete—continue motion for better score'
    addLogEntry(message, level)
  } catch (error: any) {
    const responseStatus = error?.response?.status
    if (responseStatus === 404) {
      handleImuUnsupported()
      return
    }
    const detail = error?.response?.data?.detail || error?.message || 'Calibration failed'
    calibrationError.value = detail
    addLogEntry(`IMU calibration failed: ${detail}`, 'error')
  } finally {
    if (imuSupported.value) {
      await refreshCalibrationStatus()
    } else {
      imuCalibrating.value = false
    }
  }
}

// Data loading methods
const loadSystemStatus = async () => {
  try {
    const status = await systemApi.getStatus()
    // MowerStatus has no `status`/`uptime` fields; uptime is owned by the
    // telemetry.system WS handler below. Derive status from real fields.
    systemStatus.value = status.safety_status?.emergency_stop_active
      ? 'Emergency Stop'
      : status.navigation_state || 'Unknown'
    connectionStatus.value = 'Connected'
    dataStreamText.value = '>>> SYSTEM ONLINE - DATA STREAMING ACTIVE'
  } catch (error) {
    console.error('Failed to load system status:', error)
    systemStatus.value = 'Error'
    connectionStatus.value = 'Disconnected'
    dataStreamText.value = '>>> CONNECTION LOST - ATTEMPTING RECONNECT...'
  }
}

const loadTelemetryData = async () => {
  try {
    const telemetry = await telemetryApi.getCurrent()
    
    // Update battery data
    applyBatteryMetrics(telemetry)
    
    // Update GPS data
    const lat = telemetry.position?.latitude
    const lon = telemetry.position?.longitude
    if (typeof lat === 'number' && typeof lon === 'number') {
      gpsLatitude.value = lat.toFixed(6)
      gpsLongitude.value = lon.toFixed(6)
      gpsAccuracy.value = typeof telemetry.position?.accuracy === 'number' ? telemetry.position.accuracy : null
      gpsHdop.value = typeof telemetry.position?.hdop === 'number' ? telemetry.position.hdop : null
      gpsSatellites.value = typeof telemetry.position?.satellites === 'number' ? telemetry.position.satellites : null
      gpsRtkStatus.value = telemetry.position?.rtk_status ?? null
      gpsStatus.value = gpsAccuracySummary.value
    } else {
      gpsLatitude.value = null
      gpsLongitude.value = null
      gpsAccuracy.value = null
      gpsHdop.value = null
      gpsSatellites.value = null
      gpsRtkStatus.value = null
      gpsStatus.value = 'SEARCHING...'
    }
    
    const speedValue = telemetry.position?.speed ?? telemetry.speed_mps
    if (typeof speedValue === 'number') {
      const delta = speedValue - speed.value
      speedTrend.value = speed.value > 0.1 ? (delta / speed.value) * 100 : 0
      speed.value = speedValue
    }

    // Update environmental data
    if (telemetry.environmental) {
      const env = telemetry.environmental
      temperature.value = typeof env.temperature_c === 'number' ? env.temperature_c : null
      humidity.value = typeof env.humidity_percent === 'number' ? env.humidity_percent : null
      pressure.value = typeof env.pressure_hpa === 'number' ? env.pressure_hpa : null
      altitude.value = typeof env.altitude_m === 'number' ? env.altitude_m : null
      environmentalSource.value = 'hardware'
    }

    // Update ToF data
    applyTofMetrics(telemetry)

    // Update IMU calibration snapshot
    if (telemetry.imu) {
      imuCalibrationScore.value = telemetry.imu.calibration ?? 0
      imuCalibrationStatus.value = telemetry.imu.calibration_status ?? 'unknown'
    }

    // Update motor status
    if (telemetry.motor_status) {
      currentMode.value = telemetry.motor_status.toUpperCase()
    }
    
  } catch (error) {
    console.error('Failed to load telemetry:', error)
    addLogEntry('Telemetry data unavailable', 'warning')
  }
}

const loadWeatherData = async () => {
  try {
    const weather = await weatherApi.getCurrent()
    if (typeof weather.temperature_c === 'number' && temperature.value === null) {
      temperature.value = weather.temperature_c
      environmentalSource.value = 'weather'
    }
    if (typeof weather.humidity_percent === 'number' && humidity.value === null) {
      humidity.value = weather.humidity_percent
    }
    if (pressure.value === null && weather?.pressure_hpa !== undefined) {
      const pressureValue = Number(weather.pressure_hpa)
      if (!Number.isNaN(pressureValue)) {
        pressure.value = pressureValue
      }
    }
  } catch (error) {
    console.error('Failed to load weather:', error)
  }
}

let telemetrySubscriptionsRegistered = false

function registerTelemetrySubscriptions() {
  if (telemetrySubscriptionsRegistered) return
  telemetrySubscriptionsRegistered = true

  subscribe('telemetry.power', (data) => {
    applyBatteryMetrics(data)
    dataStreamText.value =
      batteryVoltage.value === null
        ? '>>> POWER: NO READING'
        : `>>> POWER: ${batteryVoltageDisplay.value}V | EST. ${batteryLevelDisplay.value}%`
  })

  subscribe('telemetry.navigation', (data) => {
    const lat = data.position?.latitude
    const lon = data.position?.longitude
    if (typeof lat === 'number' && typeof lon === 'number') {
      gpsLatitude.value = lat.toFixed(6)
      gpsLongitude.value = lon.toFixed(6)
      gpsAccuracy.value = typeof data.position?.accuracy === 'number' ? data.position.accuracy : null
      gpsHdop.value = typeof (data.hdop ?? data.position?.hdop) === 'number' ? (data.hdop ?? data.position?.hdop) : null
      gpsSatellites.value = typeof data.position?.satellites === 'number' ? data.position.satellites : null
      gpsRtkStatus.value = data.position?.rtk_status ?? null
      gpsStatus.value = gpsAccuracySummary.value
    } else {
      gpsLatitude.value = null
      gpsLongitude.value = null
      gpsAccuracy.value = null
      gpsHdop.value = null
      gpsSatellites.value = null
      gpsRtkStatus.value = null
      gpsStatus.value = 'SEARCHING...'
    }

    const navSpeed = typeof data.speed_mps === 'number'
      ? data.speed_mps
      : typeof data.position?.speed === 'number'
        ? data.position.speed
        : null
    if (navSpeed !== null) {
      const newSpeed = navSpeed
      speedTrend.value = speed.value > 0.1 ? ((newSpeed - speed.value) / speed.value) * 100 : 0
      speed.value = newSpeed
    }
  })

  subscribe('telemetry.system', (data) => {
    if (data.uptime_seconds) {
      const uptimeSeconds = data.uptime_seconds
      const hours = Math.floor(uptimeSeconds / 3600)
      const minutes = Math.floor((uptimeSeconds % 3600) / 60)
      uptime.value = `${hours}h ${minutes}m`
    }

    if (data.safety_state) {
      if (data.safety_state === 'nominal' || data.safety_state === 'safe') {
        systemStatus.value = 'Active'
      } else if (data.safety_state === 'emergency_stop') {
        systemStatus.value = 'Emergency Stop'
      } else {
        systemStatus.value = 'Warning'
      }
    }
  })

  subscribe('telemetry.weather', (data) => {
    if (data.temperature_c !== undefined) {
      temperature.value = data.temperature_c
      environmentalSource.value = 'weather'
    }
    if (data.humidity_percent !== undefined) {
      humidity.value = data.humidity_percent
    }
  })

  subscribe('telemetry.environmental', (data) => {
    const env = data.environmental
    if (env.temperature_c !== undefined) {
      temperature.value = env.temperature_c
    }
    if (env.humidity_percent !== undefined) {
      humidity.value = env.humidity_percent
    }
    if (env.pressure_hpa !== undefined) {
      pressure.value = env.pressure_hpa
    }
    if (env.altitude_m !== undefined) {
      altitude.value = env.altitude_m
    }
    environmentalSource.value = 'hardware'
  })

  subscribe('telemetry.tof', (data) => {
    applyTofMetrics(data)
  })

  subscribe('telemetry.sensors', (data) => {
    if (data.imu) {
      imuCalibrationScore.value = data.imu.calibration ?? imuCalibrationScore.value
      imuCalibrationStatus.value = data.imu.calibration_status ?? imuCalibrationStatus.value
    }
  })

  subscribe('jobs.progress', (data) => {
    if (data.progress_percent !== undefined) {
      progress.value = data.progress_percent
    }
    runHold.value = data.obstacle_hold ?? null
    if (data.current_job && data.status) {
      const status = data.status === 'running' ? `RUNNING: ${data.current_job}` : 'IDLE'
      if (currentMode.value !== status) {
        currentMode.value = status
        addLogEntry(`Job status: ${status}`, 'info')
      }
    }
  })

  subscribe('telemetry.tractor', (data) => {
    const tractor = data?.tractor
    if (!tractor) return
    tractorEngine.value = tractor.engine
    tractorEmergencyStopActive.value = tractor.emergency_stop_active
    tractorMoving.value = tractor.moving
    tractorKillOutput.value =
      typeof tractor.engine_kill_output === 'boolean' ? tractor.engine_kill_output : undefined
  })

  if (typeof window !== 'undefined') {
    const hooks = (window as any).__APP_TEST_HOOKS__
    if (hooks) {
      hooks.telemetrySubscriptionsReady = true
    }
  }
}

// Component lifecycle and data initialization
onMounted(async () => {
  addLogEntry('Dashboard initializing...', 'info')

  if (typeof window !== 'undefined') {
    const hooks = (window as any).__APP_TEST_HOOKS__
    if (hooks) {
      hooks.telemetrySubscriptionsReady = false
      hooks.emitTelemetryMessage = (topicOrMessage: any, maybeData?: any) => {
        if (typeof topicOrMessage === 'string') {
          dispatchTestMessage({
            event: 'telemetry.data',
            topic: topicOrMessage,
            timestamp: new Date().toISOString(),
            data: maybeData,
          })
          return
        }
        const message = topicOrMessage ?? {}
        dispatchTestMessage({
          event: message.event ?? 'telemetry.data',
          topic: message.topic,
          timestamp: message.timestamp ?? new Date().toISOString(),
          data: message.data ?? message,
        })
      }
    }
  }
  registerTelemetrySubscriptions()

  // Load initial data
  await Promise.all([
    loadUnitPreference(),
    loadSystemStatus(),
    loadTelemetryData(),
    loadWeatherData(),
    refreshCalibrationStatus()
  ])

  // Connect to WebSocket for real-time updates
  try {
    addLogEntry('Establishing WebSocket connection...', 'info')
    await connect()

    if (connected.value) {
      addLogEntry('WebSocket connected - subscribing to telemetry feeds', 'success')

      // Set telemetry cadence to 5Hz for real-time dashboard
      setTimeout(() => {
        setCadence(5)
        addLogEntry('Telemetry cadence set to 5Hz', 'info')
      }, 1000)
    } else {
      addLogEntry('WebSocket connection failed - using polling mode', 'warning')
    }
  } catch (error) {
    console.error('WebSocket connection error:', error)
    addLogEntry('WebSocket unavailable - using REST API only', 'warning')
  }
  
  // Set up periodic data refresh for fallback
  const refreshInterval = setInterval(async () => {
    if (!connected.value) {
      await Promise.all([
        loadUnitPreference(),
        loadSystemStatus(),
        loadTelemetryData(),
        loadWeatherData()
      ])
    }
  }, 2000) // 0.5Hz fallback rate
  
  // Cleanup on unmount
  onUnmounted(() => {
    clearInterval(refreshInterval)
    stopCalibrationPolling()
    unsubscribe('telemetry.power')
    unsubscribe('telemetry.navigation')
    unsubscribe('telemetry.system')
    unsubscribe('telemetry.weather')
    unsubscribe('telemetry.environmental')
    unsubscribe('telemetry.tof')
    unsubscribe('telemetry.sensors')
    unsubscribe('jobs.progress')
    unsubscribe('telemetry.tractor')
    telemetrySubscriptionsRegistered = false
    if (typeof window !== 'undefined') {
      const hooks = (window as any).__APP_TEST_HOOKS__
      if (hooks) {
        hooks.telemetrySubscriptionsReady = false
      }
    }
  })
})
</script>

<style scoped>
/* 1980s Retro Dashboard Styling */
.retro-dashboard {
  padding: 0;
  background: var(--surface-0);
  color: var(--signal-cyan);
  font-family: var(--font-mono);
  min-height: 100vh;
}

/* Retro Header */
.retro-header {
  background: linear-gradient(135deg, var(--surface-2) 0%, var(--void-violet) 30%, color-mix(in srgb, var(--reactor-magenta) 55%, var(--void-black)) 70%, var(--surface-0) 100%);
  padding: 2rem;
  margin-bottom: 2rem;
  border: 2px solid var(--signal-cyan);
  border-left: 5px solid var(--reactor-magenta);
  border-right: 5px solid var(--status-warn);
  position: relative;
  overflow: hidden;
}

.header-glow {
  position: absolute;
  top: 0;
  left: -100%;
  width: 100%;
  height: 100%;
  background: linear-gradient(90deg, transparent, rgb(var(--cyan-rgb) / 0.3), rgb(var(--magenta-rgb) / 0.3), transparent);
  animation: scanline 4s linear infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes scanline {
  0% { left: -100%; }
  100% { left: 100%; }
}

.retro-title {
  font-size: 3rem;
  font-weight: 900;
  text-align: center;
  text-transform: uppercase;
  letter-spacing: 8px;
  margin: 0 0 0.5rem 0;
  font-family: var(--font-display);
  background: linear-gradient(45deg, var(--signal-cyan), var(--reactor-magenta), var(--status-warn), var(--signal-cyan));
  background-size: 400% 400%;
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  animation: titleGlow 4s ease-in-out infinite;
  animation-play-state: var(--ambient-motion);
  text-shadow: 0 0 30px rgb(var(--cyan-rgb) / calc(0.8 * var(--glow-alpha))), 0 0 60px rgb(var(--magenta-rgb) / calc(0.4 * var(--glow-alpha)));
  position: relative;
}

.retro-title::before {
  content: attr(data-text);
  position: absolute;
  top: 2px;
  left: 2px;
  z-index: -1;
  background: linear-gradient(45deg, var(--reactor-magenta), var(--signal-cyan));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  opacity: 0.3;
  animation: glitchShadow 5s ease-in-out infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes glitchShadow {
  0%, 100% { transform: translate(0, 0); }
  20% { transform: translate(-2px, 2px); }
  40% { transform: translate(2px, -1px); }
  60% { transform: translate(-1px, -2px); }
  80% { transform: translate(1px, 1px); }
}

@keyframes titleGlow {
  0%, 100% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
}

.retro-subtitle {
  text-align: center;
  font-size: 1.1rem;
  font-weight: 600;
  letter-spacing: 4px;
  color: var(--status-warn);
  margin: 0 0 1.5rem 0;
  font-family: var(--font-display);
  text-shadow: 0 0 15px rgb(var(--yellow-rgb) / calc(0.8 * var(--glow-alpha))), 0 0 30px rgb(var(--yellow-rgb) / calc(0.4 * var(--glow-alpha)));
  text-transform: uppercase;
  position: relative;
}

.retro-subtitle::after {
  content: '';
  position: absolute;
  bottom: -8px;
  left: 50%;
  transform: translateX(-50%);
  width: 200px;
  height: 2px;
  background: linear-gradient(90deg, transparent, var(--status-warn), transparent);
  animation: subtitleLine 3s ease-in-out infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes subtitleLine {
  0%, 100% { opacity: 0.6; width: 200px; }
  50% { opacity: 1; width: 300px; }
}

.data-stream {
  font-size: 0.95rem;
  text-align: center;
  color: var(--status-ok);
  font-family: var(--font-mono);
  font-weight: 600;
  letter-spacing: 2px;
  text-transform: uppercase;
  animation: dataStream 3s ease-in-out infinite;
  animation-play-state: var(--ambient-motion);
  position: relative;
  background: rgb(var(--green-rgb) / 0.05);
  padding: 0.5rem 1rem;
  border: 1px solid rgb(var(--green-rgb) / 0.3);
  border-radius: 4px;
  backdrop-filter: blur(5px);
}

.data-stream::before {
  content: '▶ ';
  animation: blink 1s linear infinite;
}

.data-stream::after {
  content: ' ◀';
  animation: blink 1s linear infinite reverse;
}

@keyframes dataStream {
  0%, 100% { 
    opacity: 0.8; 
    text-shadow: 0 0 10px rgb(var(--green-rgb) / calc(0.5 * var(--glow-alpha)));
  }
  50% { 
    opacity: 1; 
    text-shadow: 0 0 20px rgb(var(--green-rgb) / calc(0.8 * var(--glow-alpha))), 0 0 30px rgb(var(--green-rgb) / calc(0.4 * var(--glow-alpha)));
  }
}

@keyframes blink {
  0%, 50% { opacity: 1; }
  51%, 100% { opacity: 0.3; }
}

/* Dashboard Grid Layout */
.dashboard-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 1.5rem;
  margin-bottom: 2rem;
}

/* Retro Cards */
.retro-card {
  background: linear-gradient(135deg, var(--surface-0) 0%, var(--panel-navy-hi) 30%, var(--panel-navy) 70%, var(--surface-0) 100%);
  border: 2px solid var(--signal-cyan);
  border-radius: 8px;
  position: relative;
  overflow: hidden;
  backdrop-filter: blur(10px);
  box-shadow: 
    0 8px 32px rgb(var(--cyan-rgb) / calc(0.3 * var(--glow-alpha))),
    0 0 20px rgb(var(--cyan-rgb) / calc(0.2 * var(--glow-alpha))),
    inset 0 1px 0 rgba(255, 255, 255, 0.1),
    inset 0 0 30px rgb(var(--cyan-rgb) / calc(0.05 * var(--glow-alpha)));
  transition: all 0.3s ease;
}

.retro-card:hover {
  transform: translateY(-4px);
  box-shadow: 
    0 12px 40px rgb(var(--cyan-rgb) / calc(0.4 * var(--glow-alpha))),
    0 0 30px rgb(var(--cyan-rgb) / calc(0.3 * var(--glow-alpha))),
    inset 0 1px 0 rgba(255, 255, 255, 0.2),
    inset 0 0 40px rgb(var(--cyan-rgb) / calc(0.1 * var(--glow-alpha)));
  border-color: var(--signal-cyan);
}

.retro-card::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--signal-cyan), transparent);
  animation: borderScan 3s linear infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes borderScan {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(100%); }
}

.calibration-card {
  margin-bottom: 2rem;
}

/* Event Log */
.events-card {
  grid-column: 1 / -1;
}

/* Responsive Design */
@media (max-width: 768px) {
  .retro-title {
    font-size: 1.8rem;
    letter-spacing: 3px;
  }
  
  .dashboard-grid {
    grid-template-columns: 1fr;
  }

  .retro-header {
    padding: 1rem;
  }
}

@media (max-width: 480px) {
  .retro-title {
    font-size: 1.5rem;
    letter-spacing: 2px;
  }
}
</style>