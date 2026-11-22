import { beforeEach, vi } from 'vitest'
import { ref } from 'vue'

// The real plugin is a bare-global IIFE that assumes `window === globalThis`
// (true in a real browser, false under Vitest's jsdom environment, where
// arbitrary properties assigned onto `window` are not mirrored onto the
// bare global scope). It has no unit-testable behavior of its own here -
// components only call `L.gridLayer.googleMutant(...)` behind an online-only,
// real-Google-Maps-API code path - so replace it with a no-op in tests.
vi.mock('leaflet.gridlayer.googlemutant/dist/Leaflet.GoogleMutant.js', () => ({}))

class LocalStorageMock {
  private store = new Map<string, string>()

  clear() {
    this.store.clear()
  }

  getItem(key: string) {
    return this.store.has(key) ? this.store.get(key)! : null
  }

  setItem(key: string, value: string) {
    this.store.set(key, String(value))
  }

  removeItem(key: string) {
    this.store.delete(key)
  }
}

if (typeof globalThis.localStorage === 'undefined') {
  Object.defineProperty(globalThis, 'localStorage', {
    value: new LocalStorageMock(),
    configurable: true,
    enumerable: true,
    writable: true,
  })
}

const apiClient = {
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  delete: vi.fn(),
  patch: vi.fn(),
}


// Twin-lever zero-turn mower actuation — see frontend/src/stores/tractor.ts
// and frontend/src/views/TractorControlView.vue. Any test mounting either
// without these would crash on an undefined import. The starter functions
// are the press-and-hold API (start / keepalive / stop).
const getTractorState = vi.fn()
const tractorLeftLever = vi.fn()
const tractorRightLever = vi.fn()
const tractorThrottle = vi.fn()
const tractorBlade = vi.fn()
const tractorStarterStart = vi.fn()
const tractorStarterKeepalive = vi.fn()
const tractorStarterStop = vi.fn()
const getSafetyStatus = vi.fn()
const getNavigationStatus = vi.fn()
const startAutonomous = vi.fn()
const tractorStopEngine = vi.fn()
// The one E-stop function and its clear counterpart (services/api.ts).
const emergencyStop = vi.fn()
const clearEmergencyStop = vi.fn()
const telemetryApi = { getCurrent: vi.fn() }
const tractorAuthorize = vi.fn()
// Dual-controller status and INA3221 channels (05-controller-api.md). They return
// undefined unless a test sets them, which the stores treat as "unexpected response".
const getControllers = vi.fn()
const rearmControllers = vi.fn()
const getPowerChannels = vi.fn()

vi.mock('@/services/api', () => ({
  __esModule: true,
  default: apiClient,
  useApiService: () => apiClient,
  getTractorState,
  tractorLeftLever,
  tractorRightLever,
  tractorThrottle,
  tractorBlade,
  tractorStarterStart,
  tractorStarterKeepalive,
  tractorStarterStop,
  getSafetyStatus,
  getNavigationStatus,
  startAutonomous,
  tractorStopEngine,
  emergencyStop,
  clearEmergencyStop,
  telemetryApi,
  tractorAuthorize,
  getControllers,
  rearmControllers,
  getPowerChannels,
}))

type TopicCallbackEntry = {
  callback: (data: any) => void
  unsubscribe: ReturnType<typeof vi.fn>
}

const wsInstances: Array<{
  type: string
  handlers?: { onMessage?: (msg: any) => void }
  instance: any
  topicCallbacks: Map<string, TopicCallbackEntry[]>
}> = []

const useWebSocketMock = vi.fn((type: 'telemetry' | 'control' = 'telemetry', handlers?: { onMessage?: (msg: any) => void }) => {
  const topicCallbacks = new Map<string, TopicCallbackEntry[]>()

  const instance = {
    connected: ref(false),
    connecting: ref(false),
    lastMessageAt: ref(0),
    connect: vi.fn().mockResolvedValue(undefined),
    disconnect: vi.fn(),
    subscribe: vi.fn((topic: string, callback: (data: any) => void) => {
      const existing = topicCallbacks.get(topic) ?? []
      const unsubscribe = vi.fn(() => {
        const arr = topicCallbacks.get(topic)
        if (!arr) return
        const idx = arr.findIndex(entry => entry.callback === callback)
        if (idx >= 0) {
          arr.splice(idx, 1)
        }
        if (arr.length === 0) {
          topicCallbacks.delete(topic)
        }
      })

      existing.push({ callback, unsubscribe })
      topicCallbacks.set(topic, existing)
      return unsubscribe
    }),
    unsubscribe: vi.fn((topic: string, callback?: (data: any) => void) => {
      if (!callback) {
        topicCallbacks.delete(topic)
        return
      }
      const arr = topicCallbacks.get(topic)
      if (!arr) {
        return
      }
      const entry = arr.find(item => item.callback === callback)
      if (entry) {
        entry.unsubscribe()
      }
      if (topicCallbacks.get(topic)?.length === 0) {
        topicCallbacks.delete(topic)
      }
    }),
    setCadence: vi.fn(),
    ping: vi.fn(),
    listTopics: vi.fn(),
    dispatchTestMessage: vi.fn((message: any) => {
      handlers?.onMessage?.(message)
      if (message?.topic) {
        const callbacks = topicCallbacks.get(message.topic)
        callbacks?.forEach(entry => entry.callback(message.data ?? message))
      }
    }),
    __emit(topic: string, payload: any) {
      const callbacks = topicCallbacks.get(topic)
      callbacks?.forEach(entry => entry.callback(payload))
    },
  }

  wsInstances.push({ type, handlers, instance, topicCallbacks })
  return instance
})

vi.mock('@/services/websocket', () => ({
  __esModule: true,
  useWebSocket: useWebSocketMock,
}))

Object.defineProperty(globalThis, '__wsMockInstances', {
  value: wsInstances,
  configurable: true,
  enumerable: false,
  writable: false,
})

beforeEach(() => {
  apiClient.get.mockReset()
  apiClient.post.mockReset()
  apiClient.put.mockReset()
  apiClient.delete.mockReset()
  apiClient.patch.mockReset()
  getTractorState.mockReset()
  tractorLeftLever.mockReset()
  tractorRightLever.mockReset()
  tractorThrottle.mockReset()
  tractorBlade.mockReset()
  tractorStarterStart.mockReset()
  tractorStarterKeepalive.mockReset()
  tractorStarterStop.mockReset()
  getSafetyStatus.mockReset()
  getNavigationStatus.mockReset()
  startAutonomous.mockReset()
  tractorStopEngine.mockReset()
  emergencyStop.mockReset()
  clearEmergencyStop.mockReset()
  telemetryApi.getCurrent.mockReset()
  tractorAuthorize.mockReset()
  getControllers.mockReset()
  rearmControllers.mockReset()
  getPowerChannels.mockReset()
  useWebSocketMock.mockClear()
  localStorage.clear()
})
