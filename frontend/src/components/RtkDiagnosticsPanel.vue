<template>
  <div class="rtk-panel">
    <div class="panel-header">
      <h2>RTK Diagnostics</h2>
      <div class="actions">
        <button class="btn" @click="refreshNow">Refresh</button>
        <label class="poll-label">
          <input v-model="autoRefresh" type="checkbox"> Auto-refresh
        </label>
      </div>
    </div>

    <div v-if="error" class="alert alert--fault" role="alert" data-testid="rtk-error">
      <strong>{{ error }}</strong>
      <span v-if="lastOkAt"> What is shown below was last read {{ ageText }} ago.</span>
      <span v-else> Nothing is shown as fine while it cannot be read.</span>
      <button class="btn" type="button" data-testid="rtk-retry" @click="refreshNow">Retry</button>
    </div>
    <p v-else-if="lastOkAt === null" class="alert alert--unknown" role="status" data-testid="rtk-loading">
      Reading the RTK diagnostics…
    </p>
    <p v-else-if="isStale" class="alert alert--warn" role="status" data-testid="rtk-stale">
      No update for {{ ageText }}. What is shown below was true then.
    </p>

    <div class="grid">
      <div class="card" :class="{ 'card--stale': isStale || !!error }">
        <div class="card-title">NTRIP corrections</div>
        <template v-if="ntrip && ntrip.enabled === false">
          <p v-if="externalState === 'active'" class="note" data-testid="ntrip-external">
            Corrections come from a separate service on the mower
            (<code>{{ ntrip.external_service?.unit }}</code>, running), not from this backend, so their rate
            and age are not measured here. The receiver reports
            <strong>{{ gps?.rtk_status || 'no RTK status' }}</strong>.
          </p>
          <p v-else-if="receivingCorrections" class="note" data-testid="ntrip-elsewhere">
            This backend is not forwarding corrections, but the receiver reports
            <strong>{{ gps?.rtk_status }}</strong>, so corrections are reaching it from somewhere else.
          </p>
          <p v-else class="note" data-testid="ntrip-off">
            This backend is not forwarding corrections<span v-if="externalState && externalState !== 'unknown'">, and
            the separate service <code>{{ ntrip.external_service?.unit }}</code> is {{ externalState }}</span>.
            The receiver does not report an RTK solution. RTK fixed needs corrections: either that service, or
            <code>NTRIP_*</code> settings in <code>.env</code> for this backend's own forwarder (not both: they
            share the receiver's serial port).
          </p>
        </template>
        <p v-else-if="!ntrip" class="note" data-testid="ntrip-unknown">Not reported.</p>
        <template v-else>
          <div class="kv"><span>Connection</span><strong :class="ntrip.connected === true ? 'ok' : 'warn'" data-testid="ntrip-connected">{{ connectionText(ntrip.connected) }}</strong></div>
          <div class="kv"><span>Caster</span><code>{{ hostText }}</code></div>
          <div class="kv"><span>Mountpoint</span><code>{{ ntrip.mountpoint ?? 'not reported' }}</code></div>
          <div class="kv"><span>Serial</span><code>{{ serialText }}</code></div>
          <div class="kv"><span>GGA</span><span>{{ ggaText }}</span></div>
          <div class="kv"><span>Total forwarded</span><strong>{{ formatBytes(ntrip.total_bytes_forwarded) }}</strong></div>
          <div class="kv"><span>Rate</span><strong>{{ formatRate(ntrip.approx_rate_bps) }}</strong></div>
          <div class="kv"><span>Age of corrections</span><strong data-testid="ntrip-age">{{ correctionAge(ntrip) }}</strong></div>
        </template>
      </div>

      <RtkBaseCard :auto-refresh="autoRefresh" :refresh-key="refreshKey" />

      <div class="card" :class="{ 'card--stale': isStale || !!error }">
        <div class="card-title">GPS fix</div>
        <p v-if="!gps" class="note">Not reported.</p>
        <template v-if="gps">
        <div class="kv"><span>Mode</span><code>{{ gps.mode ?? 'not reported' }}</code></div>
        <div class="kv"><span>RTK status</span><strong :class="statusClass(gps.rtk_status)">{{ gps.rtk_status || 'unknown' }}</strong></div>
        <div class="kv"><span>HDOP</span><span>{{ fmtNum(gps.last_hdop) }}</span></div>
        <div class="kv"><span>Satellites</span><span>{{ gps.satellites ?? 'not reported' }}</span></div>
        <div v-if="gps?.reading" class="kv">
          <span>Lat, Lon</span>
          <code>{{ fmtNum(gps.reading.latitude) }}, {{ fmtNum(gps.reading.longitude) }}</code>
        </div>
        <div v-if="gps?.reading" class="kv">
          <span>Altitude</span>
          <span>{{ fmtNum(gps.reading.altitude) }} m</span>
        </div>
        <div v-if="gps?.reading" class="kv">
          <span>Accuracy</span>
          <span>{{ fmtNum(gps.reading.accuracy) }} m</span>
        </div>
        </template>
      </div>

      <div class="card">
        <div class="card-title">NMEA (last seen)</div>
        <details class="nmea">
          <summary>Show NMEA</summary>
          <pre>{{ formatNmea(nmea) }}</pre>
        </details>
      </div>
    </div>

    <div v-if="hardware" class="hw">
      <span>Hardware:</span>
      <code>gps_type={{ hardware.gps_type }} ntrip={{ hardware.gps_ntrip_enabled }}</code>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, onMounted, onUnmounted } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import { formatAge } from '@/utils/freshness'
import type { NtripStats, RtkGpsBlock, RtkHardwareBlock, RtkDiagnosticsResponse } from '@/types/rtk'
import RtkBaseCard from '@/components/RtkBaseCard.vue'

const api = useApiService()
const ntrip = ref<NtripStats | null>(null)
const gps = ref<RtkGpsBlock | null>(null)
const nmea = ref<Record<string, string> | null>(null)
const hardware = ref<RtkHardwareBlock | null>(null)
const autoRefresh = ref(true)
const refreshKey = ref(0) // bumped by Refresh: the base card reads its own route
let timer: ReturnType<typeof setInterval> | null = null

// A failed read keeps the last good numbers on screen, marked by how old they are,
// and says so: a swallowed error would leave a stale "connected" looking current.
const error = ref<string | null>(null)
const lastOkAt = ref<number | null>(null)
const now = ref(Date.now())
const STALE_AFTER_MS = 6000 // three 2 s polls
const isStale = computed(() => lastOkAt.value !== null && now.value - lastOkAt.value > STALE_AFTER_MS)
const ageText = computed(() => (lastOkAt.value === null ? 'never' : formatAge(now.value - lastOkAt.value)))
let clock: ReturnType<typeof setInterval> | null = null

async function load() {
  try {
    const resp = await api.get<RtkDiagnosticsResponse>('/api/v2/sensors/gps/rtk/diagnostics')
    const data = resp?.data
    // The route always answers with these three blocks; anything else is not a diagnostics reply.
    if (!data || typeof data !== 'object' || !('ntrip' in data) || !('gps' in data)) {
      error.value = 'The mower answered, but not with RTK diagnostics.'
      return
    }
    ntrip.value = data.ntrip || null
    gps.value = data.gps || null
    nmea.value = data.gps?.nmea ?? null
    hardware.value = data.hardware || null
    lastOkAt.value = Date.now()
    now.value = lastOkAt.value
    error.value = null
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the RTK diagnostics')
  }
}

const externalState = computed(() => ntrip.value?.external_service?.state ?? null)
// The receiver only reaches RTK float or fixed while corrections are arriving.
const receivingCorrections = computed(() => /RTK|FLOAT|FIX(ED)?$/i.test(gps.value?.rtk_status ?? '') && !/NO|NONE|SINGLE|GPS_FIX/i.test(gps.value?.rtk_status ?? ''))
const hostText = computed(() => {
  const n = ntrip.value
  if (!n || !n.host) return 'not reported'
  return n.port === undefined ? n.host : `${n.host}:${n.port}`
})
const serialText = computed(() => {
  const n = ntrip.value
  if (!n || !n.serial_device) return 'not reported'
  return n.baudrate === undefined ? n.serial_device : `${n.serial_device} @ ${n.baudrate}`
})
const ggaText = computed(() => {
  const n = ntrip.value
  if (!n || n.gga_configured === undefined) return 'not reported'
  return n.gga_configured ? `enabled (${n.gga_interval_s ?? '?'} s)` : 'disabled'
})
function connectionText(v: boolean | undefined) {
  return v === undefined ? 'not reported' : v ? 'connected' : 'NOT connected'
}
// "Age of corrections" is the time since the forwarder last sent bytes to the receiver.
function correctionAge(n: NtripStats) {
  if (n.last_forward_age_s === null || n.last_forward_age_s === undefined) {
    return n.connected ? 'none forwarded yet' : 'none forwarded'
  }
  return `${Number(n.last_forward_age_s).toFixed(1)} s ago`
}

function refreshNow() { load(); refreshKey.value++ }

onMounted(() => {
  load()
  timer = setInterval(() => { if (autoRefresh.value) load() }, 2000)
  clock = setInterval(() => { now.value = Date.now() }, 1000)
})

onUnmounted(() => {
  if (timer) clearInterval(timer)
  if (clock) clearInterval(clock)
})

function fmtNum(v: number | null | undefined) { return (v === null || v === undefined) ? '—' : Number(v).toFixed(3) }
function formatRate(bps: number | null | undefined) {
  if (bps === null || bps === undefined) return '—'
  const val = Number(bps)
  if (!isFinite(val)) return '—'
  if (val > 1000) return (val/1000).toFixed(1) + ' kB/s'
  return val.toFixed(0) + ' B/s'
}
function formatBytes(b: number | null | undefined) {
  if (b === null || b === undefined) return 'not reported'
  const val = Number(b)
  if (val > 1024*1024) return (val/1024/1024).toFixed(1) + ' MB'
  if (val > 1024) return (val/1024).toFixed(1) + ' KB'
  return val.toFixed(0) + ' B'
}
function statusClass(s: string | null | undefined) {
  if (!s) return ''
  if (s.includes('FIXED')) return 'ok'
  if (s.includes('FLOAT')) return 'warn'
  return ''
}
function formatNmea(obj: Record<string, string> | null) {
  if (!obj) return '—'
  const keys = Object.keys(obj)
  return keys.map(k => `${k}: ${obj[k]}`).join('\n')
}
</script>

<style scoped>
.rtk-panel {
  background: var(--secondary-dark);
  border: 1px solid var(--primary-light);
  border-radius: 8px;
}
.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.5rem 1rem;
  padding: 1rem 1.25rem;
  border-bottom: 1px solid var(--primary-light);
  background: var(--primary-dark);
}
.panel-header h2 { margin: 0; color: var(--accent-green); }
.actions { display: flex; align-items: center; gap: .75rem; }
.btn { background: var(--accent-green); color: var(--text-on-accent); border: none; padding: .5rem .9rem; cursor: pointer; border-radius: 4px; }
.btn:hover { filter: brightness(1.1); }
.poll-label { font-size: .9rem; color: var(--text-muted); }

.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; padding: 1rem; }
.card { border: 1px solid var(--primary-light); border-radius: 6px; padding: .75rem 1rem; background: rgba(0,0,0,0.25); }
.card-title { color: var(--text-muted); font-weight: 600; margin-bottom: .5rem; text-transform: uppercase; letter-spacing: .5px; }
.kv { display: flex; align-items: center; justify-content: space-between; padding: .25rem 0; gap: 1rem; }
.kv code { color: var(--accent-cyan); min-width: 0; overflow-wrap: anywhere; text-align: right; }
.ok { color: var(--accent-green); }
.warn { color: var(--warning); }
.nmea pre { white-space: pre-wrap; background: rgba(0,0,0,0.3); padding: .5rem; border-radius: 4px; border: 1px solid var(--primary-light); }
.hw { padding: 0 1rem 1rem; color: var(--text-muted); }
.alert { margin: 1rem 1rem 0; padding: .75rem 1rem; border: 1px solid var(--border-strong); border-radius: 6px; color: var(--text); overflow-wrap: anywhere; }
.alert--fault { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.12); }
.alert--warn { border-color: var(--warning); background: rgb(var(--amber-rgb) / 0.12); }
.alert--unknown { border-style: dashed; }
.alert .btn { margin-left: .75rem; min-height: var(--touch-min); }
.card--stale { border-style: dashed; opacity: .75; }
.note { margin: .25rem 0 0; color: var(--text); }
</style>
