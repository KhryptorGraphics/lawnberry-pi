import { defineStore } from 'pinia'
import { ref, computed, watch } from 'vue'
import type { SystemStatus, ConnectionStatus } from '@/types/system'
import type {
  HardwareTelemetryStream,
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
  const hardwareStreams = ref<HardwareTelemetryStream[]>([])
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

  const loadTelemetryStream = async (params?: {
    page?: number
    per_page?: number
    component_id?: string
  }) => {
    try {
      isLoading.value = true
      error.value = null

      const response = await apiService.getTelemetryStream(params)
      const data = response.data

      hardwareStreams.value = data.streams || []
      const serverNow = Date.parse(data.timestamp)
      const ages: Record<string, number> = {}
      for (const stream of hardwareStreams.value) {
        const at = Date.parse(stream.timestamp)
        if (!Number.isNaN(serverNow) && !Number.isNaN(at)) ages[stream.component_id] = Math.max(0, (serverNow - at) / 1000)
      }
      streamAgesS.value = ages
      streamsLoadedAt.value = Date.now()

      // Update latency badge
      if (data.latency_stats) {
        const avgLatency = data.latency_stats.avg_latency_ms
        const device = avgLatency <= 250 ? 'pi5' : 'pi4'
        const targetMs = device === 'pi5' ? 250 : 350

        latencyBadge.value = {
          latency_ms: avgLatency,
          status:
            avgLatency <= targetMs
              ? 'healthy'
              : avgLatency <= targetMs * 1.2
                ? 'warning'
                : 'critical',
          target_ms: targetMs,
          device,
        }
      }

      // Update RTK status
      rtkStatus.value = data.rtk_status || null

      // Update IMU orientation
      imuOrientation.value = data.imu_orientation || null

      // Extract power metrics from streams
      const powerStream = hardwareStreams.value.find((s) => s.component_id === 'power')
      if (powerStream && powerStream.power_data) {
        powerMetrics.value = {
          battery: {
            voltage: powerStream.power_data.battery_voltage,
            current: powerStream.power_data.battery_current,
            power: powerStream.power_data.battery_power,
            soc_percent: powerStream.power_data.battery_soc_percent,
            health: powerStream.power_data.battery_health,
          },
          timestamp: powerStream.timestamp,
        }
      }
    } catch (err: any) {
      error.value = err.message || 'Failed to load telemetry stream'
    } finally {
      isLoading.value = false
    }
  }

  const exportTelemetryDiagnostic = async (params?: {
    component_id?: string
    start_time?: string
    end_time?: string
  }) => {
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
