// Autonomous navigation control
export async function startAutonomous(zones?: string[]): Promise<AutonomyStartResult> {
  const response = await apiService.post<AutonomyStartResult>(
    '/api/v2/navigation/start',
    zones ? { zones } : {}
  )
  return response.data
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

/** Clear the latched E-stop. Backend refuses with 503 while the platform is disabled. */
export async function clearEmergencyStop(): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>(EMERGENCY_CLEAR_ENDPOINT, {})).data
}

// --- Zero-turn mower: twin-lever hydrostatic drive actuation ---

export async function getTractorState(): Promise<TractorState> {
  return (await apiService.get<TractorState>('/api/v2/tractor/state')).data
}
export async function tractorLeftLever(value: number): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/left-lever', { value })).data
}
export async function tractorRightLever(value: number): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/right-lever', { value })).data
}
export async function tractorThrottle(value: number): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/throttle', { value })).data
}
export async function tractorBlade(engaged: boolean): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/blade', { engaged })).data
}
export async function tractorStart(): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/starter', {})).data
}
export async function tractorStopEngine(): Promise<TractorActuatorResponse> {
  return (await apiService.post<TractorActuatorResponse>('/api/v2/tractor/stop-engine', {})).data
}
export async function tractorAuthorize(authorized: boolean): Promise<TractorAuthResult> {
  const path = authorized ? '/api/v2/tractor/authorize' : '/api/v2/tractor/revoke'
  return (await apiService.post<TractorAuthResult>(path, {})).data
}
import axios from 'axios'
import type { AxiosInstance, AxiosRequestConfig, AxiosResponse } from 'axios'
import { useAuthStore } from '@/stores/auth'
import type { AuthResponse, RefreshResponse, LoginCredentials, User } from '@/types/auth'
import type { MowerStatus } from '@/types/system'
import type {
  AutonomyStartResult,
  TractorState,
  TractorActuatorResponse,
  TractorAuthResult,
  IMUCalibrationResult,
  IMUCalibrationStatus,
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
        'X-Client-Id': clientId
      }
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
        const isRefreshCall = typeof originalRequest?.url === 'string' && originalRequest.url.includes('/auth/refresh')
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

  async post<T = any>(url: string, data?: any, config?: AxiosRequestConfig): Promise<AxiosResponse<T>> {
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

  // Telemetry API methods
  async getTelemetryStream(params?: {
    page?: number
    per_page?: number
    component_id?: string
    start_time?: string
    end_time?: string
  }) {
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

  async exportTelemetryDiagnostic(params?: {
    component_id?: string
    start_time?: string
    end_time?: string
  }) {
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
      responseType: 'blob'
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
      if (error?.response?.status === 404) {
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

// Composable for use in Vue components
export function useApiService() {
  return apiService
}

export default apiService