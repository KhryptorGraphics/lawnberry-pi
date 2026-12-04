// Exercises the REAL services/websocket.ts (the global mock in vitest.setup.ts
// is switched off for this file) against a fake WebSocket and fake timers.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'

vi.unmock('@/services/websocket')

class FakeWebSocket {
  static OPEN = 1
  static CLOSED = 3
  static instances: FakeWebSocket[] = []
  readyState = 0
  sent: any[] = []
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onerror: ((e: unknown) => void) | null = null
  onmessage: ((e: { data: string }) => void) | null = null

  constructor(public url: string) {
    FakeWebSocket.instances.push(this)
  }
  send(raw: string) {
    this.sent.push(JSON.parse(raw))
  }
  close() {
    if (this.readyState === FakeWebSocket.CLOSED) return
    this.readyState = FakeWebSocket.CLOSED
    this.onclose?.()
  }
  // test drivers
  open() {
    this.readyState = FakeWebSocket.OPEN
    this.onopen?.()
  }
  fail() {
    this.onerror?.(new Error('refused'))
    this.close()
  }
  deliver(topic: string, data: unknown) {
    this.onmessage?.({ data: JSON.stringify({ event: 'telemetry.data', topic, data, timestamp: '' }) })
  }
  frames(type: string, topic?: string) {
    return this.sent.filter((f) => f.type === type && (topic === undefined || f.topic === topic))
  }
}

type Mod = typeof import('@/services/websocket')
let mod: Mod
const sockets = () => FakeWebSocket.instances
const last = () => sockets()[sockets().length - 1]

beforeEach(async () => {
  vi.useFakeTimers()
  FakeWebSocket.instances = []
  vi.stubGlobal('WebSocket', FakeWebSocket)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
  mod = await import('@/services/websocket')
  mod.resetSharedSocketsForTests()
})

afterEach(() => {
  mod.resetSharedSocketsForTests()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('shared WebSocket connection', () => {
  it('opens ONE connection however many consumers call useWebSocket()', async () => {
    const handles = Array.from({ length: 8 }, () => mod.useWebSocket())
    handles.forEach((h) => void h.connect())
    expect(sockets()).toHaveLength(1)

    last().open()
    await Promise.all(handles.map((h) => h.connect()))

    expect(sockets()).toHaveLength(1)
    expect(sockets()[0].url).toContain('/api/v2/ws/telemetry')
    expect(handles.every((h) => h.connected.value)).toBe(true)
  })

  it('reference-counts topics: one subscribe frame, unsubscribe only when the last listener leaves', () => {
    const a = mod.useWebSocket()
    const b = mod.useWebSocket()
    void a.connect()
    last().open()

    const offA = a.subscribe('telemetry.navigation', () => undefined)
    const offB = b.subscribe('telemetry.navigation', () => undefined)
    expect(last().frames('subscribe', 'telemetry.navigation')).toHaveLength(1)

    offA()
    expect(last().frames('unsubscribe', 'telemetry.navigation')).toHaveLength(0)

    offB()
    expect(last().frames('unsubscribe', 'telemetry.navigation')).toHaveLength(1)
  })

  it('delivers a message to every listener of its topic and to no other', () => {
    const a = mod.useWebSocket()
    const b = mod.useWebSocket()
    void a.connect()
    last().open()
    const gotA = vi.fn()
    const gotB = vi.fn()
    const other = vi.fn()
    a.subscribe('telemetry.system', gotA)
    b.subscribe('telemetry.system', gotB)
    b.subscribe('telemetry.power', other)

    last().deliver('telemetry.system', { safety_state: 'nominal' })

    expect(gotA).toHaveBeenCalledWith({ safety_state: 'nominal' })
    expect(gotB).toHaveBeenCalledWith({ safety_state: 'nominal' })
    expect(other).not.toHaveBeenCalled()
  })

  it("keeps other consumers' listeners when one handle unsubscribes a whole topic or disconnects", () => {
    const view = mod.useWebSocket()
    const store = mod.useWebSocket()
    void view.connect()
    last().open()
    const storeListener = vi.fn()
    view.subscribe('telemetry.navigation', () => undefined)
    store.subscribe('telemetry.navigation', storeListener)

    view.unsubscribe('telemetry.navigation') // no callback: this handle's listeners only
    view.disconnect()

    last().deliver('telemetry.navigation', { position: null })
    expect(storeListener).toHaveBeenCalledTimes(1)
    expect(store.connected.value).toBe(true)
    expect(last().frames('unsubscribe')).toHaveLength(0)
  })

  it('reconnects with growing, capped backoff and re-subscribes', () => {
    const handle = mod.useWebSocket()
    handle.subscribe('telemetry.tractor', () => undefined)
    void handle.connect()
    last().open()
    expect(handle.connected.value).toBe(true)

    last().close() // link drops
    expect(handle.connected.value).toBe(false)
    expect(sockets()).toHaveLength(1)

    vi.advanceTimersByTime(999)
    expect(sockets()).toHaveLength(1) // not before the 1 s base delay
    vi.advanceTimersByTime(300) // 1 s + up to 250 ms jitter
    expect(sockets()).toHaveLength(2)

    last().open()
    expect(handle.connected.value).toBe(true)
    expect(last().frames('subscribe', 'telemetry.tractor')).toHaveLength(1)
  })

  it('never gives up, and schedules one retry per failure even when error and close both fire', () => {
    const handle = mod.useWebSocket()
    void handle.connect()
    for (let attempt = 1; attempt <= 12; attempt++) {
      last().fail() // onerror then onclose
      vi.advanceTimersByTime(mod.reconnectDelayMs(attempt) + 300)
      expect(sockets()).toHaveLength(attempt + 1)
    }
    expect(handle.connected.value).toBe(false)
  })

  it('caps the backoff at 15 s', () => {
    expect([1, 2, 3, 4, 5, 6, 20].map(mod.reconnectDelayMs)).toEqual([
      1000, 2000, 4000, 8000, 15000, 15000, 15000,
    ])
  })

  it('reports connected from the socket, not from the connect() call', async () => {
    const handle = mod.useWebSocket()
    const pending = handle.connect()
    expect(handle.connected.value).toBe(false)
    last().fail()
    await pending // resolves, does not reject
    expect(handle.connected.value).toBe(false)
  })

  it("drops a component's listeners when its scope is disposed, without touching others", async () => {
    const { effectScope } = await import('vue')
    const store = mod.useWebSocket()
    void store.connect()
    last().open()
    store.subscribe('telemetry.weather', () => undefined)

    const scope = effectScope()
    scope.run(() => mod.useWebSocket().subscribe('telemetry.weather', () => undefined))
    expect(mod.getSharedSocket().listenerCount('telemetry.weather')).toBe(2)

    scope.stop() // the view unmounts without unsubscribing
    expect(mod.getSharedSocket().listenerCount('telemetry.weather')).toBe(1)
    expect(last().frames('unsubscribe')).toHaveLength(0)
  })
})
