import { getCurrentScope, onScopeDispose, ref, type Ref } from 'vue'
import type { TelemetryTopicPayloadMap } from '@/types/telemetry'

export interface WebSocketMessage {
  event: string
  topic?: string
  timestamp: string
  data?: unknown
  client_id?: string
}

type Listener = (data: any) => void
export type SocketChannel = 'telemetry' | 'control'

const RECONNECT_BASE_MS = 1000
const RECONNECT_MAX_MS = 15_000
const HEARTBEAT_MS = 25_000
const PONG_TIMEOUT_MS = 60_000
const DEFAULT_CADENCE_HZ = 5
const WS_OPEN = 1 // WebSocket.OPEN, by value: test doubles do not always carry the static

/** Delay before reconnect attempt `attempt` (1-based): 1 s, 2 s, 4 s … capped at 15 s. */
export function reconnectDelayMs(attempt: number): number {
  return Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** Math.max(0, attempt - 1))
}

let lastWsErrorLogAt = 0

/**
 * One connection per channel, shared by every `useWebSocket()` caller.
 * Topics are reference-counted: the first listener sends `subscribe`, the last
 * one to leave sends `unsubscribe`. The socket reconnects forever with capped
 * exponential backoff and re-subscribes on every open.
 */
export class WebSocketService {
  /** True only while the socket is open. Driven by onopen/onclose, never assumed. */
  readonly connected = ref(false)
  readonly connecting = ref(false)
  /** Client-clock time (ms) of the last message of any kind; 0 before the first. */
  readonly lastMessageAt = ref(0)

  private ws: WebSocket | null = null
  private listeners = new Map<string, Listener[]>()
  private reconnectAttempts = 0
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null
  private lastPongAt = 0
  private wanted = false
  private openWaiters: Array<() => void> = []
  private cadenceHz = DEFAULT_CADENCE_HZ

  private urlCandidates: string[]
  private urlIndex = 0

  constructor(url: string) {
    // Candidates: the primary path, then the legacy one without the /api/v2 prefix.
    try {
      const u = new URL(url)
      const path = u.pathname
      const altPath = path.startsWith('/api/v2/ws/')
        ? path.replace(/^\/api\/v2\/ws\//, '/ws/')
        : path === '/api/v2/ws'
          ? '/ws'
          : path
      const primary = `${u.protocol}//${u.host}${path}`
      const alt = `${u.protocol}//${u.host}${altPath}`
      this.urlCandidates = alt === primary ? [primary] : [primary, alt]
    } catch {
      this.urlCandidates = [url]
    }
  }

  // Browsers cannot set an Authorization header on a WebSocket handshake, so the
  // backend (_authorize_websocket) accepts the bearer token as a query param.
  private appendToken(url: string): string {
    let token = ''
    try {
      token = (typeof localStorage !== 'undefined' && localStorage.getItem('auth_token')) || ''
    } catch {
      token = ''
    }
    if (!token) return url
    return `${url}${url.includes('?') ? '&' : '?'}access_token=${encodeURIComponent(token)}`
  }

  /**
   * Open the shared connection if it is not already open or opening.
   * Resolves on open, or once the first attempt has failed and a retry is
   * scheduled; it never rejects. Read `connected` for the real state.
   */
  connect(): Promise<void> {
    this.wanted = true
    if (this.connected.value) return Promise.resolve()
    // Known down and waiting to retry: don't make callers wait out the backoff.
    if (this.reconnectTimer) return Promise.resolve()
    const waiter = new Promise<void>((resolve) => this.openWaiters.push(resolve))
    if (!this.ws) this.open()
    return waiter
  }

  private settleWaiters() {
    const waiters = this.openWaiters
    this.openWaiters = []
    waiters.forEach((resolve) => resolve())
  }

  private open() {
    this.connecting.value = true
    const base = this.urlCandidates[this.urlIndex] ?? this.urlCandidates[0]
    let socket: WebSocket
    try {
      socket = new WebSocket(this.appendToken(base))
    } catch {
      this.handleClosed(null, false)
      return
    }
    this.ws = socket
    let opened = false

    socket.onopen = () => {
      opened = true
      this.reconnectAttempts = 0
      this.connecting.value = false
      this.connected.value = true
      for (const topic of this.listeners.keys()) this.send({ type: 'subscribe', topic })
      this.send({ type: 'set_cadence', cadence_hz: this.cadenceHz })
      this.startHeartbeat()
      this.settleWaiters()
    }

    socket.onmessage = (event) => {
      try {
        this.handleMessage(JSON.parse(event.data))
      } catch (error) {
        console.error('Failed to parse WebSocket message:', error)
      }
    }

    socket.onerror = (error) => {
      const now = Date.now()
      if (now - lastWsErrorLogAt > 15_000) {
        console.error('WebSocket error:', error)
        lastWsErrorLogAt = now
      }
    }

    // onclose always follows onerror, so reconnect is scheduled here only:
    // one place, one timer.
    socket.onclose = () => this.handleClosed(socket, opened)
  }

  private handleClosed(socket: WebSocket | null, wasOpen: boolean) {
    if (socket && this.ws !== socket) return // a stale socket we already replaced
    this.ws = null
    this.stopHeartbeat()
    this.connected.value = false
    this.connecting.value = false
    this.settleWaiters()
    if (!this.wanted) return
    // A path that never opened may be the wrong one (old proxy): try the other next.
    if (!wasOpen && this.urlCandidates.length > 1) {
      this.urlIndex = (this.urlIndex + 1) % this.urlCandidates.length
    }
    this.scheduleReconnect()
  }

  private scheduleReconnect() {
    if (this.reconnectTimer) return
    this.reconnectAttempts++
    const delay = reconnectDelayMs(this.reconnectAttempts) + Math.floor(Math.random() * 250)
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null
      if (this.wanted) this.open()
    }, delay)
  }

  private send(payload: Record<string, unknown>) {
    if (this.ws && this.ws.readyState === WS_OPEN) {
      this.ws.send(JSON.stringify(payload))
    }
  }

  private handleMessage(message: WebSocketMessage) {
    this.lastMessageAt.value = Date.now()
    switch (message.event) {
      case 'telemetry.data':
        if (message.topic) this.emitToListeners(message.topic, message.data)
        break
      case 'subscription.error':
        console.error('Subscription error:', message)
        break
      case 'pong':
        this.lastPongAt = Date.now()
        break
      default:
        // connection.established, subscription.confirmed, unknown: nothing to do
        break
    }
  }

  private emitToListeners(topic: string, data: any) {
    // Copy: a listener may unsubscribe itself while we iterate.
    for (const callback of [...(this.listeners.get(topic) ?? [])]) {
      try {
        callback(data)
      } catch (err) {
        console.error(`WebSocket listener for topic "${topic}" failed:`, err)
      }
    }
  }

  onTopic(topic: string, callback: Listener) {
    const existing = this.listeners.get(topic)
    if (existing) {
      existing.push(callback)
      return
    }
    this.listeners.set(topic, [callback])
    this.send({ type: 'subscribe', topic })
  }

  offTopic(topic: string, callback: Listener) {
    const existing = this.listeners.get(topic)
    if (!existing) return
    const index = existing.indexOf(callback)
    if (index === -1) return
    existing.splice(index, 1)
    if (existing.length === 0) {
      this.listeners.delete(topic)
      this.send({ type: 'unsubscribe', topic })
    }
  }

  listenerCount(topic: string): number {
    return this.listeners.get(topic)?.length ?? 0
  }

  setCadence(cadenceHz: number) {
    this.cadenceHz = cadenceHz
    this.send({ type: 'set_cadence', cadence_hz: cadenceHz })
  }

  ping() {
    this.send({ type: 'ping' })
  }

  listTopics() {
    this.send({ type: 'list_topics' })
  }

  /** Close for good: no reconnect, all listeners dropped. Used by tests and full shutdown. */
  close() {
    this.wanted = false
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
    this.stopHeartbeat()
    const socket = this.ws
    this.ws = null
    socket?.close()
    this.listeners.clear()
    this.reconnectAttempts = 0
    this.connected.value = false
    this.connecting.value = false
    this.settleWaiters()
  }

  get isConnected(): boolean {
    return this.ws?.readyState === WS_OPEN
  }

  private startHeartbeat() {
    this.lastPongAt = Date.now()
    this.stopHeartbeat()
    // Application-level ping keeps proxies and tunnels from idling the socket out.
    this.heartbeatTimer = setInterval(() => {
      this.ping()
      if (Date.now() - this.lastPongAt > PONG_TIMEOUT_MS) {
        console.warn('WebSocket heartbeat stale; forcing reconnect')
        this.ws?.close()
      }
    }, HEARTBEAT_MS)
  }

  private stopHeartbeat() {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer)
      this.heartbeatTimer = null
    }
  }

  dispatchTestMessage(message: WebSocketMessage) {
    this.handleMessage(message)
  }
}

const sharedServices = new Map<SocketChannel, WebSocketService>()

function channelUrl(type: SocketChannel): string {
  // Behind a reverse proxy, location.protocol already reflects X-Forwarded-Proto.
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}/api/v2/ws/${type}`
}

/** The single shared service for a channel, created on first use. */
export function getSharedSocket(type: SocketChannel = 'telemetry'): WebSocketService {
  let service = sharedServices.get(type)
  if (!service) {
    service = new WebSocketService(channelUrl(type))
    sharedServices.set(type, service)
  }
  return service
}

/** Test hook: close and forget every shared connection. */
export function resetSharedSocketsForTests() {
  sharedServices.forEach((service) => service.close())
  sharedServices.clear()
}

export interface SocketHandle {
  connected: Ref<boolean>
  connecting: Ref<boolean>
  lastMessageAt: Ref<number>
  connect: () => Promise<void>
  disconnect: () => void
  subscribe: {
    <K extends keyof TelemetryTopicPayloadMap>(
      topic: K,
      callback: (data: TelemetryTopicPayloadMap[K]) => void
    ): () => void
    (topic: string, callback: (data: unknown) => void): () => void
  }
  unsubscribe: {
    <K extends keyof TelemetryTopicPayloadMap>(
      topic: K,
      callback?: (data: TelemetryTopicPayloadMap[K]) => void
    ): void
    (topic: string, callback?: (data: unknown) => void): void
  }
  setCadence: (hz: number) => void
  ping: () => void
  listTopics: () => void
  dispatchTestMessage: (message: WebSocketMessage) => void
}

/**
 * A handle on the shared connection. Each caller gets its own handle, and a
 * handle only ever removes the listeners it added: `unsubscribe(topic)` with no
 * callback and `disconnect()` leave every other consumer's subscriptions alone.
 */
export function useWebSocket(type: SocketChannel = 'telemetry'): SocketHandle {
  const service = getSharedSocket(type)
  const own: Array<{ topic: string; callback: Listener }> = []

  const release = (match: (entry: { topic: string; callback: Listener }) => boolean) => {
    for (let i = own.length - 1; i >= 0; i--) {
      if (!match(own[i])) continue
      service.offTopic(own[i].topic, own[i].callback)
      own.splice(i, 1)
    }
  }

  // A component's (or store's) listeners go when its scope goes, so a view that
  // never unsubscribes cannot leak one listener per visit onto the shared socket.
  if (getCurrentScope()) onScopeDispose(() => release(() => true))

  const subscribe = ((topic: string, callback: Listener) => {
    own.push({ topic, callback })
    service.onTopic(topic, callback)
    return () => release((e) => e.topic === topic && e.callback === callback)
  }) as SocketHandle['subscribe']

  const unsubscribe = ((topic: string, callback?: Listener) => {
    release((e) => e.topic === topic && (!callback || e.callback === callback))
  }) as SocketHandle['unsubscribe']

  return {
    connected: service.connected,
    connecting: service.connecting,
    lastMessageAt: service.lastMessageAt,
    connect: () => service.connect(),
    // Releases this handle's subscriptions only; the shared socket stays up.
    disconnect: () => release(() => true),
    subscribe,
    unsubscribe,
    setCadence: (hz: number) => service.setCadence(hz),
    ping: () => service.ping(),
    listTopics: () => service.listTopics(),
    dispatchTestMessage: (message: WebSocketMessage) => service.dispatchTestMessage(message),
  }
}
