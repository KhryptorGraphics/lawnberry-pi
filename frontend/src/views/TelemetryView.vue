<template>
  <div class="telemetry-view">
    <div class="page-header">
      <h1>Telemetry</h1>
      <p class="text-muted">Real-time sensor data, diagnostics, and export</p>
    </div>

    <div class="toolbar">
      <span class="badge" :class="connClass">{{ connectionLabel }}</span>
      <span v-if="latencyBadge" class="badge" :class="`badge-${latencyBadge.status}`">
        Latency {{ Math.round(latencyBadge.latency_ms) }} ms · target {{ latencyBadge.target_ms }} ms ({{ latencyBadge.device }})
      </span>
      <span class="spacer" />
      <button class="btn btn-secondary" :disabled="isLoading" @click="refresh">
        {{ isLoading ? 'Refreshing…' : 'Refresh' }}
      </button>
      <button class="btn btn-primary" :disabled="isLoading" @click="exportDiagnostic">Export</button>
    </div>

    <TiltWarning
      class="tilt-top"
      dialect="terminal"
      :roll="imuOrientation?.roll_deg ?? null"
      :pitch="imuOrientation?.pitch_deg ?? null"
    />

    <p v-if="error" class="error-banner" role="alert">
      {{ error }} The last good readings stay on screen, marked by their age.
      <button class="btn btn-secondary" type="button" :disabled="isLoading" @click="refresh">Retry</button>
    </p>

    <div class="metric-grid">
      <MetricWidget
        label="RTK Fix"
        :value="rtkFixLabel"
        icon="🛰️"
        :variant="rtkVariant"
        v-bind="cardFreshness('gps')"
      />
      <MetricWidget label="Satellites" :value="rtkStatus?.satellites ?? '—'" icon="📡" v-bind="cardFreshness('gps')" />
      <MetricWidget
        label="HDOP"
        :value="hdopDisplay"
        icon="🎯"
        :variant="hdopVariant"
        v-bind="cardFreshness('gps')"
      />
      <MetricWidget
        label="Battery (est. from voltage)"
        :value="batterySoc"
        unit="%"
        icon="🔋"
        :variant="batteryVariant"
        :show-progress="batterySoc !== '—'"
        :max-value="100"
        progress-label="charge"
        v-bind="cardFreshness('power')"
      />
      <MetricWidget
        label="Battery Voltage"
        :value="fmt(powerMetrics?.battery?.voltage)"
        unit="V"
        icon="⚡"
        v-bind="cardFreshness('power')"
      />
      <MetricWidget
        label="Roll"
        :value="fmt(imuOrientation?.roll_deg)"
        unit="°"
        icon="🧭"
        v-bind="cardFreshness('imu')"
      />
      <MetricWidget
        label="Pitch"
        :value="fmt(imuOrientation?.pitch_deg)"
        unit="°"
        icon="🧭"
        v-bind="cardFreshness('imu')"
      />
      <MetricWidget
        label="Yaw"
        :value="fmt(imuOrientation?.yaw_deg)"
        unit="°"
        icon="🧭"
        v-bind="cardFreshness('imu')"
      />
    </div>

    <section class="panel-section">
      <h2>RTK / GPS</h2>
      <RtkDiagnosticsPanel />
    </section>

    <section v-if="imuOrientation" class="panel-section">
      <h2>IMU calibration</h2>
      <div class="metric-grid">
        <MetricWidget
          label="System"
          :value="imuOrientation.calibration_sys"
          :max-value="3"
          show-progress
          :variant="calVariant(imuOrientation.calibration_sys)"
        />
        <MetricWidget
          label="Gyro"
          :value="imuOrientation.calibration_gyro"
          :max-value="3"
          show-progress
          :variant="calVariant(imuOrientation.calibration_gyro)"
        />
        <MetricWidget
          label="Accel"
          :value="imuOrientation.calibration_accel"
          :max-value="3"
          show-progress
          :variant="calVariant(imuOrientation.calibration_accel)"
        />
        <MetricWidget
          label="Mag"
          :value="imuOrientation.calibration_mag"
          :max-value="3"
          show-progress
          :variant="calVariant(imuOrientation.calibration_mag)"
        />
      </div>
    </section>

    <section v-if="hardwareStreams.length" class="panel-section">
      <h2>Hardware streams</h2>
      <div class="card">
        <table class="stream-table">
          <thead>
            <tr><th>Component</th><th>Status</th><th>Latency</th><th>Updated</th></tr>
          </thead>
          <tbody>
            <tr v-for="s in hardwareStreams" :key="s.component_id">
              <td>{{ s.component_id }}</td>
              <td><span class="badge" :class="`badge-${streamBadge(s.status)}`">{{ s.status }}</span></td>
              <td>{{ Math.round(s.latency_ms) }} ms</td>
              <td>{{ shortTime(s.timestamp) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <p v-else-if="!isLoading" class="text-muted empty">
      No hardware streams reported yet. Telemetry populates once sensors are publishing.
    </p>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { storeToRefs } from 'pinia'
import { useSystemStore } from '@/stores/system'
import MetricWidget from '@/components/MetricWidget.vue'
import RtkDiagnosticsPanel from '@/components/RtkDiagnosticsPanel.vue'
import TiltWarning from '@/components/TiltWarning.vue'

const system = useSystemStore()
const {
  connectionStatus,
  isLoading,
  error,
  latencyBadge,
  rtkStatus,
  imuOrientation,
  powerMetrics,
  hardwareStreams,
  streamAgesS,
  streamsLoadedAt,
} = storeToRefs(system)

// Per-card freshness: each reading is as old as its own stream was when the server answered,
// plus the time since this page received the answer. A component with no stream is said so.
// ponytail: 10 s is chosen, not documented; it is a few poll intervals (the page polls every 3 s).
const CARD_STALE_S = 10
const nowMs = ref(Date.now())
const clock = setInterval(() => (nowMs.value = Date.now()), 1000)
function cardFreshness(component: string): { ageS: number | null; stale: boolean; note: string | null } {
  if (streamsLoadedAt.value === null) return { ageS: null, stale: false, note: error.value ? 'Not read' : 'Reading…' }
  const base = streamAgesS.value[component]
  if (base === undefined) return { ageS: null, stale: true, note: 'No stream reported' }
  const age = base + Math.max(0, nowMs.value - streamsLoadedAt.value) / 1000
  return { ageS: age, stale: age > CARD_STALE_S, note: null }
}

let timer: ReturnType<typeof setInterval> | null = null

async function refresh() {
  await system.loadTelemetryStream()
}

async function exportDiagnostic() {
  try {
    await system.exportTelemetryDiagnostic()
  } catch {
    /* error surfaced via store.error */
  }
}

const connectionLabel = computed(() => connectionStatus.value)
const connClass = computed(() =>
  connectionStatus.value === 'connected'
    ? 'badge-healthy'
    : connectionStatus.value === 'error'
      ? 'badge-critical'
      : 'badge-warning'
)

const RTK_LABELS: Record<string, string> = {
  no_fix: 'No fix',
  gps_fix: 'GPS',
  dgps_fix: 'DGPS',
  rtk_float: 'RTK float',
  rtk_fixed: 'RTK fixed',
}
const rtkFixLabel = computed(() =>
  rtkStatus.value ? (RTK_LABELS[rtkStatus.value.fix_type] ?? rtkStatus.value.fix_type) : '—'
)
const rtkVariant = computed(() => {
  const f = rtkStatus.value?.fix_type
  if (f === 'rtk_fixed') return 'success'
  if (f === 'rtk_float' || f === 'dgps_fix') return 'warning'
  return 'danger'
})
const hdopDisplay = computed(() => (rtkStatus.value ? rtkStatus.value.hdop.toFixed(2) : '—'))
const hdopVariant = computed(() => {
  const h = rtkStatus.value?.hdop
  if (h == null) return 'info'
  if (h <= 1.0) return 'success'
  if (h <= 2.0) return 'warning'
  return 'danger'
})

const batterySoc = computed<number | string>(() => {
  const soc = powerMetrics.value?.battery?.soc_percent
  return soc == null ? '—' : Math.round(soc)
})
const batteryVariant = computed(() => {
  const soc = powerMetrics.value?.battery?.soc_percent
  if (soc == null) return 'info'
  if (soc > 50) return 'success'
  if (soc > 20) return 'warning'
  return 'danger'
})

function fmt(v: number | null | undefined): string {
  return v == null ? '—' : v.toFixed(1)
}
function calVariant(level: number): 'success' | 'warning' | 'danger' {
  return level >= 3 ? 'success' : level >= 1 ? 'warning' : 'danger'
}
function streamBadge(status: string): string {
  return status === 'healthy' ? 'healthy' : status === 'warning' ? 'warning' : 'critical'
}
function shortTime(ts: string): string {
  const d = new Date(ts)
  return isNaN(d.getTime()) ? ts : d.toLocaleTimeString()
}

onMounted(async () => {
  await refresh()
  timer = setInterval(refresh, 3000)
})
onUnmounted(() => {
  if (timer) clearInterval(timer)
  clearInterval(clock)
})
</script>

<style scoped>
.telemetry-view { padding: 0; }
.page-header { margin-bottom: 1.5rem; }
.page-header h1 { margin-bottom: 0.25rem; }
.toolbar { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 1rem; flex-wrap: wrap; }
.spacer { flex: 1; }
.metric-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 1rem;
  margin-bottom: 1.5rem;
}
.panel-section { margin-bottom: 1.5rem; }
.panel-section h2 { font-size: 1.1rem; margin-bottom: 0.75rem; }
.text-muted { color: var(--text-muted); }
.badge { padding: 0.25rem 0.6rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
.badge-healthy { background: rgb(var(--green-rgb) / 0.15); color: var(--status-ok); border: 1px solid var(--status-ok); text-shadow: 0 0 10px rgb(var(--green-rgb) / calc(0.7 * var(--glow-alpha))); }
.badge-warning { background: rgb(var(--yellow-rgb) / 0.15); color: var(--status-warn); border: 1px solid var(--status-warn); text-shadow: 0 0 10px rgb(var(--yellow-rgb) / calc(0.7 * var(--glow-alpha))); }
.badge-critical { background: rgb(var(--red-rgb) / 0.15); color: var(--status-fault); border: 1px solid var(--status-fault); text-shadow: 0 0 10px rgb(var(--red-rgb) / calc(0.7 * var(--glow-alpha))); }
.error-banner { background: rgb(var(--red-rgb) / 0.12); color: var(--status-fault); border: 1px solid rgb(var(--red-rgb) / 0.35); padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 1rem; }
.empty { padding: 1rem 0; }
.tilt-top { margin-bottom: 1rem; }
.card {
  background: linear-gradient(135deg, var(--surface-0) 0%, var(--panel-navy-hi) 30%, var(--panel-navy) 70%, var(--surface-0) 100%);
  border: 2px solid var(--signal-cyan);
  border-radius: 8px;
  backdrop-filter: blur(10px);
  box-shadow: 0 8px 32px rgb(var(--cyan-rgb) / calc(0.3 * var(--glow-alpha))), 0 0 20px rgb(var(--cyan-rgb) / calc(0.2 * var(--glow-alpha))), inset 0 1px 0 rgba(255,255,255,0.1), inset 0 0 30px rgb(var(--cyan-rgb) / calc(0.05 * var(--glow-alpha)));
  padding: 1.5rem;
}
.stream-table { width: 100%; border-collapse: collapse; }
.stream-table th, .stream-table td { text-align: left; padding: 0.6rem 0.75rem; border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.15); }
.stream-table th { font-weight: 600; color: var(--text-muted); }
.btn {
  padding: 0.75rem 1.5rem;
  border-radius: 6px;
  font-weight: 700;
  cursor: pointer;
  background: linear-gradient(135deg, var(--panel-navy-hi), var(--panel-navy), var(--panel-navy-lo));
  border: 2px solid var(--signal-cyan);
  color: var(--signal-cyan);
  font-family: inherit;
  text-transform: uppercase;
  letter-spacing: 2px;
  backdrop-filter: blur(10px);
  box-shadow: 0 4px 15px rgb(var(--cyan-rgb) / calc(0.2 * var(--glow-alpha))), inset 0 1px 0 rgba(255,255,255,0.1);
  transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.btn:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--signal-cyan), var(--surface-0));
  color: var(--text-on-accent);
  box-shadow: 0 0 20px rgb(var(--cyan-rgb) / calc(0.8 * var(--glow-alpha)));
}
.btn:focus-visible { outline: 2px solid var(--accent-green); outline-offset: 2px; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-secondary { border-color: var(--text-muted); color: var(--text-muted); box-shadow: none; }
.btn-secondary:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--text-muted), var(--surface-0));
  color: var(--text-on-accent);
  box-shadow: 0 0 15px rgb(var(--ink-rgb) / 0.5);
}
</style>
