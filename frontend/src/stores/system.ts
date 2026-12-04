import { defineStore } from 'pinia'
import { ref, computed, watch } from 'vue'
import type { SystemStatus, ConnectionStatus } from '@/types/system'
import type {
  TelemetryStreamItem,
  TelemetryStreamResponse,
  TelemetrySnapshot,
  TelemetryLatencyBadge,
  RTKStatus,
  IMUOrientation,
  PowerMetrics,
} from '@/types/telemetry'
import { useWebSocket } from '@/services/websocket'
import apiService, { getTractorState, telemetryApi } from '@/services/api'

export type Platform = 'unknown' | 'mower' | 'tractor'
/** 'unknown' must never be shown as real hardware. */
export type DataMode = 'unknown' | 'sim' | 'real'
export type SafetyState = 'unknown' | 'nominal' | 'emergency_stop'

export const useSystemStore = defineStore('system', () => {
  const status = ref<SystemStatus>('unknown')
  const connectionStatus = ref<ConnectionStatus>('disconnected')
  const telemetryData = ref<any>(null)
  const isLoading = ref(false)
  const error = ref<string | null>(null)

  // Which physical platform is configured on this backend — resolved once via
  // GET /tractor/state's `enabled` field (fixed at backend process start from
  // config/tractor.yaml, not live-repolled). Nav (App.vue) must fail OPEN on
  // 'unknown': show both /control and /tractor links until this resolves, and
  // never guess 'mower' just because the fetch is slow or failed.
  const platform = ref<Platform>('unknown')

  // Telemetry-specific state
  const latencyBadge = ref<TelemetryLatencyBadge | null>(null)
  const rtkStatus = ref<RTKStatus | null>(null)
  const imuOrientation = ref<IMUOrientation | null>(null)
  const powerMetrics = ref<PowerMetrics | null>(null)
  const hardwareStreams = ref<TelemetryStreamItem[]>([])
  // How old each component's reading was when the server built the response: the response's own
  // timestamp minus the stream's, both from the server's clock, so no client/server skew. Add the
  // time since `streamsLoadedAt` (client clock) for the age now. Absent component: no stream.
  const streamAgesS = ref<Record<string, number>>({})
  const streamsLoadedAt = ref<number | null>(null)

  const { connect, disconnect, connected, subscribe } = useWebSocket()

  // --- Live link state for the app shell ---------------------------------
  // Client-clock time the last telemetry.system message arrived (null: none yet).
  const lastTelemetryAt = ref<number | null>(null)
  const safetyState = ref<SafetyState>('unknown')
  // SIM vs real hardware. Only GET /dashboard/telemetry's `simulated` boolean can
  // say "real": the telemetry.system topic forwards `source` alone, and the hub
  // can send source "hardware" while SIM_MODE=1. A `source` of "simulated" is
  // still enough to say "sim".
  const dataMode = ref<DataMode>('unknown')
  let unsubscribeSystem: (() => void) | null = null

  const isOnline = computed(() => connectionStatus.value === 'connected')
  const isSystemHealthy = computed(() => status.value === 'active')

  const fetchDataMode = async () => {
    try {
      const snapshot = await telemetryApi.getCurrent()
      if (typeof snapshot?.simulated === 'boolean') {
        dataMode.value = snapshot.simulated ? 'sim' : 'real'
      } else if (snapshot?.source === 'simulated') {
        dataMode.value = 'sim'
      }
    } catch {
      // Leave the last known mode; 'unknown' stays unknown.
    }
  }

  const onSystemTelemetry = (data: { safety_state?: string; source?: string } | null) => {
    lastTelemetryAt.value = Date.now()
    const reported = data?.safety_state
    safetyState.value =
      reported === 'emergency_stop' || reported === 'nominal' ? reported : 'unknown'
    if (data?.source === 'simulated') dataMode.value = 'sim'
    status.value = reported === 'emergency_stop' ? 'error' : reported === 'nominal' ? 'active' : 'unknown'
  }

  // The footer follows the socket for real: every open, close and retry.
  watch(connected, (isConnected) => {
    if (isConnected) {
      connectionStatus.value = 'connected'
      void fetchDataMode() // a backend restart may have changed SIM_MODE
    } else if (connectionStatus.value === 'connected') {
      connectionStatus.value = 'disconnected'
    }
  })

  const initialize = async () => {
    try {
      isLoading.value = true
      error.value = null

      // Independent of the WS connect below: never let a slow/failed platform
      // fetch block or fail overall initialization.
      void fetchPlatform()
      void fetchDataMode()

      if (!unsubscribeSystem) unsubscribeSystem = subscribe('telemetry.system', onSystemTelemetry)
      connectionStatus.value = 'connecting'
      await connect()
      connectionStatus.value = connected.value ? 'connected' : 'disconnected'
    } catch (err: any) {
      error.value = err.message || 'System initialization failed'
      connectionStatus.value = 'error'
    } finally {
      isLoading.value = false
    }
  }

  const fetchPlatform = async () => {
    try {
      const tractorState = await getTractorState()
      platform.value = tractorState.enabled ? 'tractor' : 'mower'
    } catch {
      // Fail open: stay 'unknown' rather than guessing 'mower' on a fetch failure.
      platform.value = 'unknown'
    }
  }

  const shutdown = async () => {
    unsubscribeSystem = null
    await disconnect()
    connectionStatus.value = 'disconnected'
    status.value = 'unknown'
    safetyState.value = 'unknown'
    lastTelemetryAt.value = null
  }

  // The backend's rtk_status strings (sensor manager) as the page's fix types.
  const RTK_FIX: Record<string, RTKStatus['fix_type']> = {
    RTK_FIXED: 'rtk_fixed',
    RTK_FLOAT: 'rtk_float',
    DGPS: 'dgps_fix',
    GPS_FIX: 'gps_fix',
    NO_FIX: 'no_fix',
  }

  /** Sensor values from GET /dashboard/telemetry. A missing block clears its reading: nothing is kept as if fresh. */
  const applySnapshot = (snap: TelemetrySnapshot, ages: Record<string, number>) => {
    const pos = snap.position
    if (pos && pos.latitude != null && pos.hdop != null && pos.satellites != null) {
      rtkStatus.value = {
        fix_type: RTK_FIX[String(pos.rtk_status ?? '').toUpperCase()] ?? 'gps_fix',
        status_message: pos.rtk_fallback_message ?? '',
        satellites: pos.satellites,
        hdop: pos.hdop,
        requires_remediation: false,
      }
      ages.gps = 0
    } else rtkStatus.value = null

    const imu = snap.imu
    if (imu && imu.roll != null && imu.pitch != null) {
      imuOrientation.value = {
        roll_deg: imu.roll,
        pitch_deg: imu.pitch,
        yaw_deg: imu.yaw ?? null,
        calibration: imu.calibration ?? null,
        health_status: imu.orientation_health ?? null,
      }
      ages.imu = 0
    } else imuOrientation.value = null

    const bat = snap.battery
    if (bat && bat.voltage != null) {
      powerMetrics.value = {
        battery: {
          voltage: bat.voltage,
          current: snap.power?.battery_current ?? null,
          power: snap.power?.battery_power ?? null,
          soc_percent: bat.percentage ?? null,
          stale: bat.stale ?? null,
        },
        timestamp: snap.power?.timestamp ?? snap.timestamp ?? '',
      }
      ages.power = Math.max(0, bat.age_s ?? 0)
    } else powerMetrics.value = null
  }

  /**
   * What the Telemetry page shows. Two reads, because the backend splits it:
   * GET /telemetry/stream is the per-component health table (status, latency),
   * GET /dashboard/telemetry carries the sensor values. Ages are the backend's
   * own (battery.age_s) or 0 for a block read just now.
   */
  const loadTelemetryStream = async (params?: { limit?: number; since?: string }) => {
    isLoading.value = true
    error.value = null
    const [stream, snapshot] = await Promise.allSettled([
      apiService.getTelemetryStream({ limit: 50, ...params }),
      telemetryApi.getCurrent() as Promise<TelemetrySnapshot>,
    ])
    const failed: string[] = []

    if (stream.status === 'fulfilled') {
      const data = stream.value.data as Partial<TelemetryStreamResponse>
      const items = Array.isArray(data?.items) ? data.items : []
      // Newest row per component: the table is one line per component.
      const latest = new Map<string, TelemetryStreamItem>()
      for (const item of items) {
        const seen = latest.get(item.component_id)
        if (!seen || Date.parse(item.timestamp) > Date.parse(seen.timestamp)) latest.set(item.component_id, item)
      }
      hardwareStreams.value = [...latest.values()]
      const avg = data?.latency_summary_ms?.avg
      if (items.length && typeof avg === 'number') {
        const device = avg <= 250 ? 'pi5' : 'pi4'
        const targetMs = device === 'pi5' ? 250 : 350
        latencyBadge.value = {
          latency_ms: avg,
          status: avg <= targetMs ? 'healthy' : avg <= targetMs * 1.2 ? 'warning' : 'critical',
          target_ms: targetMs,
          device,
        }
      } else latencyBadge.value = null
    } else failed.push('component health')

    if (snapshot.status === 'fulfilled' && snapshot.value && typeof snapshot.value === 'object') {
      const ages: Record<string, number> = {}
      applySnapshot(snapshot.value, ages)
      streamAgesS.value = ages
      streamsLoadedAt.value = Date.now()
    } else failed.push('sensor readings')

    if (failed.length) error.value = `Could not read ${failed.join(' or ')} from the mower.`
    isLoading.value = false
  }

  const exportTelemetryDiagnostic = async (params?: { component?: string; start?: string; end?: string }) => {
    try {
      isLoading.value = true
      error.value = null

      const response = await apiService.exportTelemetryDiagnostic(params)

      // Create a download link
      const url = window.URL.createObjectURL(new Blob([response.data]))
      const link = document.createElement('a')
      link.href = url
      link.setAttribute('download', `telemetry-diagnostic-${new Date().toISOString()}.json`)
      document.body.appendChild(link)
      link.click()
      link.remove()
      window.URL.revokeObjectURL(url)
    } catch (err: any) {
      error.value = err.message || 'Failed to export telemetry diagnostic'
      throw err
    } finally {
      isLoading.value = false
    }
  }

  return {
    status,
    connectionStatus,
    telemetryData,
    isLoading,
    error,
    isOnline,
    isSystemHealthy,
    platform,
    fetchPlatform,
    initialize,
    fetchDataMode,
    wsConnected: connected,
    lastTelemetryAt,
    safetyState,
    dataMode,
    shutdown,
    // Telemetry state
    latencyBadge,
    rtkStatus,
    imuOrientation,
    powerMetrics,
    hardwareStreams,
    streamAgesS,
    streamsLoadedAt,
    // Telemetry methods
    loadTelemetryStream,
    exportTelemetryDiagnostic,
  }
})
