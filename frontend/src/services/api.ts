import axios from 'axios'
import type { AxiosInstance, AxiosRequestConfig, AxiosResponse } from 'axios'
import { useAuthStore } from '@/stores/auth'
import type { AuthResponse, RefreshResponse, LoginCredentials, User } from '@/types/auth'
import type { MowerStatus, StatusV2 } from '@/types/system'
import type {
  AutonomyResult,
  TractorState,
  TractorActuatorResponse,
  TractorAuthResult,
  StarterReply,
  IMUCalibrationResult,
  IMUCalibrationStatus,
  AttestationInfo,
  AttestationAccepted,
} from '@/types/control'

const CLIENT_ID_STORAGE_KEY = 'lawnberry-client-id'
const CLIENT_ID_GLOBAL_KEY = '__LAWN_CLIENT_ID__'

function generateClientId(): string {
  const randomId = `web-${Math.random().toString(36).slice(2)}-${Date.now().toString(36)}`

  if (typeof window !== 'undefined') {
    try {
      const existing = window.localStorage?.getItem(CLIENT_ID_STORAGE_KEY)
      if (existing) {
        return existing
      }
      window.localStorage?.setItem(CLIENT_ID_STORAGE_KEY, randomId)
      return randomId
    } catch (error) {
      /* localStorage unavailable, fall through */
    }
  }

  const globalScope = globalThis as Record<string, unknown>
  const existingGlobal = globalScope[CLIENT_ID_GLOBAL_KEY]
  if (typeof existingGlobal === 'string' && existingGlobal.length > 0) {
    return existingGlobal
  }
  globalScope[CLIENT_ID_GLOBAL_KEY] = randomId
  return randomId
}

class ApiService {
  private client: AxiosInstance

  constructor() {
    // Compute default base URL from current origin to use frontend proxy (/api and /api/v2)
    const defaultBase = ''
    const clientId = generateClientId()
    this.client = axios.create({
      baseURL: defaultBase,
      timeout: 10000,
      headers: {
        'Content-Type': 'application/json',
        'X-Client-Id': clientId,
      },
    })

    // Request interceptor to add auth token
    this.client.interceptors.request.use(
      (config) => {
        const authStore = useAuthStore()
        if (authStore.token) {
          config.headers.Authorization = `Bearer ${authStore.token}`
        }
        return config
      },
      (error) => {
        return Promise.reject(error)
      }
    )

    // Response interceptor: on 401, refresh once and retry (skip for the refresh call itself to avoid looping)
    this.client.interceptors.response.use(
      (response) => response,
      async (error) => {
        const originalRequest = error.config
        const isRefreshCall =
          typeof originalRequest?.url === 'string' && originalRequest.url.includes('/auth/refresh')
        if (error.response?.status === 401 && !isRefreshCall && !originalRequest?._retried) {
          const authStore = useAuthStore()
          const refreshed = await authStore.refreshToken()
          if (refreshed && authStore.token) {
            originalRequest._retried = true
            originalRequest.headers = originalRequest.headers || {}
            originalRequest.headers.Authorization = `Bearer ${authStore.token}`
            return this.client(originalRequest)
          }
        }
        return Promise.reject(error)
      }
    )
  }

  async get<T = any>(url: string, config?: AxiosRequestConfig): Promise<AxiosResponse<T>> {
    return this.client.get<T>(url, config)
  }

  async post<T = any>(
    url: string,
    data?: any,
    config?: AxiosRequestConfig
  ): Promise<AxiosResponse<T>> {
    return this.client.post<T>(url, data, config)
  }

  async put<T = any>(url: string, data?: any): Promise<AxiosResponse<T>> {
    return this.client.put<T>(url, data)
  }

  async delete<T = any>(url: string): Promise<AxiosResponse<T>> {
    return this.client.delete<T>(url)
  }

  async patch<T = any>(url: string, data?: any): Promise<AxiosResponse<T>> {
    return this.client.patch<T>(url, data)
  }

  // Telemetry API methods.
  // GET /api/v2/telemetry/stream takes `limit` (1..500) and `since`, and answers
  // {items, latency_summary_ms, next_since}. Checked against the SIM backend.
  async getTelemetryStream(params?: { limit?: number; since?: string }) {
    const query = new URLSearchParams()
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null) {
          query.append(key, String(value))
        }
      })
    }
    const queryString = query.toString()
    return this.get(`/api/v2/telemetry/stream${queryString ? `?${queryString}` : ''}`)
  }

  // GET /api/v2/telemetry/export takes `component`, `start`, `end` and `format` (csv by default).
  async exportTelemetryDiagnostic(params?: { component?: string; start?: string; end?: string }) {
    const query = new URLSearchParams()
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null) {
          query.append(key, String(value))
        }
      })
    }
    const queryString = query.toString()
    return this.client.get(`/api/v2/telemetry/export${queryString ? `?${queryString}` : ''}`, {
      responseType: 'blob',
    })
  }
}

// Singleton instance
const apiService = new ApiService()

// Auth
export const authApi = {
  login: async (credentials: LoginCredentials): Promise<AuthResponse> =>
    (await apiService.post<AuthResponse>('/api/v2/auth/login', credentials)).data,
  logout: async (): Promise<void> => {
    await apiService.post('/api/v2/auth/logout')
  },
  refresh: async (): Promise<RefreshResponse> =>
    (await apiService.post<RefreshResponse>('/api/v2/auth/refresh')).data,
  getProfile: async (): Promise<User> => (await apiService.get<User>('/api/v2/auth/profile')).data,
}

// Dashboard system status
export const systemApi = {
  getStatus: async (): Promise<MowerStatus> =>
    (await apiService.get<MowerStatus>('/api/v2/dashboard/status')).data,
}

export const settingsApi = {
  getSettings: async (): Promise<Record<string, unknown>> =>
    (await apiService.get<Record<string, unknown>>('/api/v2/settings')).data,
}

export const telemetryApi = {
  getCurrent: async () =>
    // Hardware response can be slow; override the default 10s timeout
    (await apiService.get('/api/v2/dashboard/telemetry', { timeout: 30000 })).data,
}

export const weatherApi = {
  getCurrent: async (params?: { lat?: number; lon?: number }) => {
    const query = new URLSearchParams()
    if (params?.lat !== undefined) query.append('lat', String(params.lat))
    if (params?.lon !== undefined) query.append('lon', String(params.lon))
    const path = query.toString() ? `/api/v2/weather/current?${query}` : '/api/v2/weather/current'
    const response = await apiService.get(path)
    // Backend contract (GET /api/v2/weather/current): { timestamp, source, temperature_c, humidity_percent, pressure_hpa }
    return response.data as {
      timestamp: string
      source: string
      temperature_c: number
      humidity_percent: number
      pressure_hpa: number
    }
  },
}

export const maintenanceApi = {
  runImuCalibration: async (): Promise<IMUCalibrationResult> => {
    try {
      // Calibration routine takes ~18-20s on hardware; override default 10s timeout
      return (
        await apiService.post<IMUCalibrationResult>(
          '/api/v2/maintenance/imu/calibrate',
          {},
          { timeout: 30000 }
        )
      ).data
    } catch (error: any) {
      // 404: no route. 501: the backend has the route but not the routine on hardware.
      if (error?.response?.status === 404 || error?.response?.status === 501) {
        const unsupported = new Error('IMU calibration endpoint not available')
        ;(unsupported as any).unsupported = true
        throw unsupported
      }
      throw error
    }
  },
  getImuCalibrationStatus: async (): Promise<IMUCalibrationStatus> => {
    try {
      return (await apiService.get<IMUCalibrationStatus>('/api/v2/maintenance/imu/calibrate')).data
    } catch (error: any) {
      if (error?.response?.status === 404) {
        return { in_progress: false, last_result: undefined, supported: false }
      }
      throw error
    }
  },
}

// ---------------------------------------------------------------------------
// Autonomy, E-stop and the zero-turn mower. Every path here is checked against
// backend/src/api/routers/{autonomy,tractor}.py; there is no other copy of a
// tractor endpoint name in the frontend.
// ---------------------------------------------------------------------------

/** HTTP 200 whatever happens; a refusal is `status: 'rejected'` with `detail`. */
export async function startAutonomous(zones?: string[]): Promise<AutonomyResult> {
  return (await apiService.post<AutonomyResult>('/api/v2/navigation/start', zones ? { zones } : {}))
    .data
}

export async function getNavigationStatus(): Promise<{
  mode: string
  active: boolean
  mission_id: string | null
  mission_status: string | null
  completion_percentage: number
}> {
  return (await apiService.get('/api/v2/navigation/status')).data
}

// --- Emergency stop: the ONE place the endpoints are named -----------------
// Every E-stop control in the UI (app-shell button, Tractor page, stores) goes
// through these two functions, so the endpoint can be changed here only.
export const EMERGENCY_STOP_ENDPOINT = '/api/v2/tractor/emergency-stop'
export const EMERGENCY_CLEAR_ENDPOINT = '/api/v2/tractor/clear-emergency'

/** Latch the shared E-stop. Always available on the backend (no auth, no platform gate). */
export async function emergencyStop(): Promise<TractorActuatorResponse> {
  // Short timeout: an operator must learn quickly that the stop was NOT confirmed.
  return (
    await apiService.post<TractorActuatorResponse>(EMERGENCY_STOP_ENDPOINT, {}, { timeout: 4000 })
  ).data
}

/**
 * Clear the latched E-stop. The backend refuses with 503 while the platform is
 * disabled in config and with 409 while a tilt or obstacle interlock is still
 * active; both carry a `detail` the caller must show.
 */
export async function clearEmergencyStop(): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>(EMERGENCY_CLEAR_ENDPOINT, {})).data
}

// --- Zero-turn mower: twin-lever hydrostatic drive actuation ---

// Lever and throttle writes are serialised by the caller (stores/leverSender);
// a short timeout keeps a dead link from holding the queue for the 10 s default.
const ACTUATOR_TIMEOUT_MS = 2500

// `durationMs`: how long the mower keeps the command in force (the backend's
// command deadman; clamped to config/tractor.yaml command_deadman.max_hold_ms).
export async function getTractorState(): Promise<TractorState> {
  return (await apiService.get<TractorState>('/api/v2/tractor/state')).data
}
export async function tractorLeftLever(
  value: number,
  durationMs?: number
): Promise<TractorActuatorResponse> {
  return (
    await apiService.post<TractorActuatorResponse>(
      '/api/v2/tractor/left-lever',
      durationMs === undefined ? { value } : { value, duration_ms: durationMs },
      { timeout: ACTUATOR_TIMEOUT_MS }
    )
  ).data
}
export async function tractorRightLever(
  value: number,
  durationMs?: number
): Promise<TractorActuatorResponse> {
  return (
    await apiService.post<TractorActuatorResponse>(
      '/api/v2/tractor/right-lever',
      durationMs === undefined ? { value } : { value, duration_ms: durationMs },
      { timeout: ACTUATOR_TIMEOUT_MS }
    )
  ).data
}
export async function tractorThrottle(
  value: number,
  durationMs?: number
): Promise<TractorActuatorResponse> {
  return (
    await apiService.post<TractorActuatorResponse>(
      '/api/v2/tractor/throttle',
      durationMs === undefined ? { value } : { value, duration_ms: durationMs },
      { timeout: ACTUATOR_TIMEOUT_MS }
    )
  ).data
}
export async function tractorBlade(engaged: boolean): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/blade', { engaged })).data
}
/** Marks the engine off in software. No engine-kill output exists yet. Always accepted. */
export async function tractorStopEngine(): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/stop-engine', {})).data
}
export async function tractorAuthorize(authorized: boolean): Promise<TractorAuthResult> {
  const path = authorized ? '/api/v2/tractor/authorize' : '/api/v2/tractor/revoke'
  return (await apiService.post<TractorAuthResult>(path, {})).data
}

// --- Operator attestation (owner ruling R17) ---------------------------------
// The sentence is the backend's: the client shows what GET serves and posts it back
// unchanged with the distance the operator typed. There is no copy of the wording here.
export const ATTEST_ENDPOINT = '/api/v2/tractor/attest'

export async function getAttestation(): Promise<AttestationInfo> {
  return (await apiService.get<AttestationInfo>(ATTEST_ENDPOINT)).data
}

/**
 * 409 with `detail` when refused: the clear distance is not set ("attestation distance not
 * set"), the E-stop is latched, the wording changed, or the distance is not the one in it.
 */
export async function postAttestation(sentence: string, distanceM: number): Promise<AttestationAccepted> {
  return (await apiService.post<AttestationAccepted>(ATTEST_ENDPOINT, { sentence, distance_m: distanceM }))
    .data
}

// --- Press-and-hold starter (owner decision D6) -----------------------------
// The relay is on only while start + keepalive keep arriving. These calls use a
// short timeout on purpose: an unanswered keepalive is a lost link, and the
// caller treats it as one.
export const STARTER_START_ENDPOINT = '/api/v2/tractor/starter/start'
export const STARTER_KEEPALIVE_ENDPOINT = '/api/v2/tractor/starter/keepalive'
export const STARTER_STOP_ENDPOINT = '/api/v2/tractor/starter/stop'
const STARTER_REQUEST_TIMEOUT_MS = 1500

export async function tractorStarterStart(): Promise<StarterReply> {
  return (
    await apiService.post<StarterReply>(
      STARTER_START_ENDPOINT,
      {},
      { timeout: STARTER_REQUEST_TIMEOUT_MS }
    )
  ).data
}

export async function tractorStarterKeepalive(
  crankId?: number,
  timeoutMs: number = STARTER_REQUEST_TIMEOUT_MS
): Promise<StarterReply> {
  return (
    await apiService.post<StarterReply>(
      STARTER_KEEPALIVE_ENDPOINT,
      crankId === undefined ? {} : { crank_id: crankId },
      { timeout: timeoutMs }
    )
  ).data
}

/**
 * Release the starter. Always accepted by the backend.
 * `beacon: true` is for a page that is going away (hidden, closing): a
 * keepalive `fetch` is the one request the browser still delivers after the
 * page is gone, which an axios call is not.
 */
export async function tractorStarterStop(opts?: {
  beacon?: boolean
}): Promise<StarterReply | null> {
  if (opts?.beacon && typeof fetch === 'function') {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      'X-Client-Id': generateClientId(),
    }
    try {
      const token = localStorage.getItem('auth_token')
      if (token) headers.Authorization = `Bearer ${token}`
    } catch {
      /* storage unavailable: the stop route needs no auth anyway */
    }
    await fetch(STARTER_STOP_ENDPOINT, { method: 'POST', keepalive: true, headers, body: '{}' })
    return null
  }
  return (
    await apiService.post<StarterReply>(
      STARTER_STOP_ENDPOINT,
      {},
      { timeout: STARTER_REQUEST_TIMEOUT_MS }
    )
  ).data
}

// --- Dual-controller status (plan/2026-11-22-alignment/05-controller-api.md) ---
// These return `unknown` on purpose: the store validates the body with the
// guards in types/controllers.ts before anything is shown, so a proxy error
// page or an empty `{}` can never be mistaken for a status.
export const CONTROLLERS_ENDPOINT = '/api/v2/controllers'
export const CONTROLLERS_REARM_ENDPOINT = '/api/v2/controllers/rearm'
export const POWER_CHANNELS_ENDPOINT = '/api/v2/power/channels'

export async function getControllers(): Promise<unknown> {
  return (await apiService.get<unknown>(CONTROLLERS_ENDPOINT, { timeout: 5000 })).data
}

/**
 * Clear the latched failover fault the backend reports. It changes the
 * reported state and nothing on the machine. 409 carries the reason in
 * `detail`; 400 means operator_confirmed was not true.
 */
export async function rearmControllers(): Promise<unknown> {
  return (await apiService.post<unknown>(CONTROLLERS_REARM_ENDPOINT, { operator_confirmed: true }))
    .data
}

export const HALOW_LINK_CHECK_ENDPOINT = '/api/v2/halow/link/check'

/**
 * Run one HaLow link check now and return the fresh link status (models/halow_link.py).
 * Read-only: the check never recovers anything. A check probes the access point for up to
 * count x timeout + 2 s (11 s with the defaults), hence the longer timeout.
 */
export async function checkHalowLink(): Promise<unknown> {
  return (await apiService.post<unknown>(HALOW_LINK_CHECK_ENDPOINT, {}, { timeout: 20000 })).data
}

export async function getPowerChannels(): Promise<unknown> {
  return (await apiService.get<unknown>(POWER_CHANNELS_ENDPOINT, { timeout: 5000 })).data
}

/** Safety chain state (tilt and obstacle interlocks). GET /api/v2/status. */
export async function getSafetyStatus(): Promise<StatusV2> {
  return (await apiService.get<StatusV2>('/api/v2/status')).data
}

// Composable for use in Vue components
export function useApiService() {
  return apiService
}

export default apiService
