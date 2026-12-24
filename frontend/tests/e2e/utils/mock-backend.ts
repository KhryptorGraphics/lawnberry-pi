import type { Page, Request, Route } from '@playwright/test'
import { TractorSim } from './tractor-sim'
import { controllersExample, powerExamples } from '../../unit/helpers/controllersFixtures'
import type { MockFeature } from './mock-feature'
import { keepSecrets, maskSecrets, mergeSystem, settingsRejection } from './mock-settings-extra'
import { MockSchedules } from './mock-schedules'
import { MockHistory } from './mock-history'
import { MockCoverage } from './mock-coverage'
import { MockSettingsExtra } from './mock-settings-extra'
import { MockDiagnostics } from './mock-diagnostics'
import { MockTeach } from './mock-teach'
import { MockStereo } from './mock-stereo'
import { MockAi } from './mock-ai'
import { MockImu } from './mock-imu'
import { MockOps } from './mock-ops'
import { MockRecording } from './mock-recording'

export interface WebSocketScriptEntry {
  /** Delay before dispatching message after socket opens (ms) */
  delayMs?: number
  /** JSON serialisable message delivered to the client */
  message: Record<string, unknown>
}

export type HttpMethod = 'GET' | 'POST' | 'PUT' | 'DELETE' | 'PATCH'

interface MockRequestLogEntry {
  method: HttpMethod
  path: string
  body?: any
}

const jsonHeaders = {
  'content-type': 'application/json; charset=utf-8',
}

export class MockBackend {
  private requestLog: MockRequestLogEntry[] = []

  /** Feature mocks (schedules, history, coverage, diagnostics ...), asked before the 404. */
  private features: MockFeature[] = []

  /** Register a feature mock; returns it so a spec can keep the handle. */
  public use<T extends MockFeature>(feature: T): T {
    // Newest first: a feature a spec registers answers before the defaults below.
    this.features.unshift(feature)
    return feature
  }

  private wsScript: WebSocketScriptEntry[] = []

  // Every fixture below has the shape the real backend answered in SIM_MODE=1 on
  // 2026-11-22 (field names and types; the values are plausible, not recorded).

  /** GET/PUT /map/configuration: the backend keeps the envelope the client wrote, as an opaque blob. */
  private mapEnvelope: any = { zones: [], provider: 'google-maps', updated_by: 'system' }

  /** The saved map envelope, live (feature mocks read it; a spec may push zones before launch). */
  public get savedMap(): any {
    return this.mapEnvelope
  }

  /** GET /dashboard/telemetry. Environment and speed are NOT in it: they come on the WebSocket topics. */
  private telemetryState: any = {
    latency_ms: 0.5,
    source: 'hardware',
    simulated: true,
    battery: {
      percentage: 87.5,
      voltage: 12.6,
      percent_source: 'voltage_estimate',
      stale: false,
      age_s: 0,
    },
    power: {
      battery_voltage: 12.6,
      battery_current: -2.0,
      battery_power: -25.2,
      battery: { voltage: 12.6, current: -2.0, power: -25.2, soc_percent: null },
    },
    temperatures: { cpu: null, ambient: 24.2 },
    position: {
      latitude: 37.7749,
      longitude: -122.4194,
      altitude: 18.4,
      accuracy: 0.7,
      gps_mode: 'lc29h_uart',
      satellites: 14,
      hdop: 0.9,
      rtk_status: 'RTK_FIXED',
      rtk_fallback_message: null,
      // websocket_hub.POSITION_TRUST_KEYS: every position block carries these.
      fix_state: 'simulated',
      age_s: 0.2,
      stale: false,
      heading: 114.0,
      heading_source: 'gps_course',
      heading_uncertainty_deg: 4.0,
      heading_age_s: 0.4,
      heading_reason: null,
    },
    imu: {
      roll: 1.2,
      pitch: -0.8,
      yaw: 114.0,
      calibration: 3,
      orientation_health: 'healthy',
      orientation_message: null,
    },
    tof: {
      left: { distance_mm: 320, range_status: 'valid', signal_strength: null },
      right: { distance_mm: 340, range_status: 'valid', signal_strength: null },
    },
  }

  /** GET /dashboard/status (MowerStatus). */
  private dashboardStatus: any = {
    position: null,
    battery_percentage: 87.5,
    power_mode: 'NORMAL',
    navigation_state: 'IDLE',
    // The PTO relay has no contact readback: observed state unknown, last command off.
    blade_active: null,
    blade_commanded: false,
  }

  /** GET /weather/current. */
  private weatherSnapshot = {
    source: 'bme280',
    temperature_c: 24.5,
    humidity_percent: 58,
    pressure_hpa: 1013,
    altitude_m: null,
  }

  /** The snapshot as WeatherService.annotate() serves it (SIM backend: a BME280 reading is simulated). */
  private weatherNow() {
    const w: Record<string, any> = { ...this.weatherSnapshot, timestamp: new Date().toISOString() }
    const available = w.source !== 'unavailable'
    return {
      ...w,
      available,
      reason: available
        ? null
        : 'No temperature, humidity or pressure reading is available: the BME280 sensor is not initialised or is offline, and no external weather source is configured.',
      simulated: available && w.source === 'bme280',
      provides: {
        temperature: w.temperature_c != null,
        humidity: w.humidity_percent != null,
        pressure: w.pressure_hpa != null,
        rain: false,
        wind: false,
        forecast: false,
      },
      provides_note: 'No rain, wind or forecast source is configured.',
    }
  }

  // The settings routes are key-value stores: PUT merges whatever the client
  // sends and GET returns the merged bag. The backend's own default keys come
  // first; the rest are the keys the Settings page writes.
  private settingsState = {
    system: {
      profile_version: '1.0.0',
      hardware: { platform: 'pi5', ai_accelerator: 'hailo8l' },
      network: { hostname: 'lawnberry.local', backend_port: 8081 },
      telemetry: { cadence_hz: 5, latency_targets: { pi5_ms: 250, pi4b_ms: 350 } },
      simulation_mode: true,
      ai_acceleration: 'hailo8l',
      device_name: 'LawnBerry Pi',
      timezone: 'UTC',
      ui: { unit_system: 'metric' },
      debug_mode: false,
    },
    security: {
      level: 'password_only',
      auth_level: 'password',
      session_timeout_minutes: 15,
      require_https: false,
      auto_lock_manual_control: true,
    },
    remote: {
      enabled: false,
      provider: 'disabled',
      method: 'none',
      cloudflare_token: '',
      ngrok_token: '',
      custom_domain: '',
      auto_tls: false,
    },
    maps: {
      provider: 'osm',
      bypass_external: false,
      api_key: null as string | null,
      style: 'satellite',
    },
  }

  // --- Locally hosted aerial imagery (backend/src/api/routers/map_imagery.py) ---
  // The same rules as the backend: zoom 19, blocks of 4 x 4 tiles aligned to the
  // block grid, at most 64 blocks per download, one job at a time.
  private imageryRegions: any[] = []

  private imageryJob: any = {
    state: 'idle',
    blocks_total: 0,
    blocks_done: 0,
    tiles_written: 0,
    error: null,
    started_at: null,
    finished_at: null,
    bbox: null,
  }

  /** When set, the next imagery download ends as failed with this sentence. */
  public imageryFailure: string | null = null

  /** Every tile URL a page asked for, by kind: nothing may reach the internet in a test. */
  public readonly tileRequests: { usgs: string[]; local: string[]; other: string[] } = {
    usgs: [],
    local: [],
    other: [],
  }

  private static tileXY(lon: number, lat: number): [number, number] {
    const n = 2 ** 19
    const x = Math.floor(((lon + 180) / 360) * n)
    const y = Math.floor(((1 - Math.asinh(Math.tan((lat * Math.PI) / 180)) / Math.PI) / 2) * n)
    return [x, y]
  }

  private static tileLonLat(x: number, y: number): [number, number] {
    const n = 2 ** 19
    return [
      (x / n) * 360 - 180,
      (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n))) * 180) / Math.PI,
    ]
  }

  private imageryStatus() {
    return {
      source: {
        id: 'usgs-naip',
        name: 'USDA NAIP aerial imagery (USGS National Map)',
        attribution: 'USDA NAIP, USGS The National Map',
        licence: 'Public domain (US Government work)',
        host: 'imagery.nationalmap.gov',
        coverage: 'United States',
        ground_sample_m: '0.3 to 0.6',
        ground_sample_note: 'varies by state and year',
      },
      tile_url_template: '/map-tiles/naip/{z}/{x}/{y}.jpg',
      zoom: 19,
      regions: this.imageryRegions,
      cache_bytes: this.imageryRegions.reduce((sum, r) => sum + r.bytes, 0),
      job: this.imageryJob,
      limits: { max_blocks: 64, max_tiles: 1024, max_cache_bytes: 500 * 1024 * 1024 },
      note: 'Imagery is fetched from the USGS server only when a download is asked for, then served from this mower.',
    }
  }

  /** POST /map/imagery/download: [status, body], by the backend's own rules. */
  private startImageryDownload(body: any): [number, any] {
    const refuse = (
      status: number,
      detail: string,
      field: string | null = 'bbox'
    ): [number, any] => [status, { detail, errors: [{ field, message: detail }] }]
    const box = body?.bbox
    if (
      !Array.isArray(box) ||
      box.length !== 4 ||
      !box.every((v: unknown) => typeof v === 'number' && Number.isFinite(v))
    ) {
      return refuse(422, 'bbox must be four finite numbers: west, south, east, north.')
    }
    const [west, south, east, north] = box as number[]
    if (
      !(west >= -180 && west < east && east <= 180 && south >= -85 && south < north && north <= 85)
    ) {
      return refuse(422, 'bbox is not a valid west < east, south < north box.')
    }
    const [x0, y0] = MockBackend.tileXY(west, north)
    const [x1, y1] = MockBackend.tileXY(east, south)
    const bx0 = Math.floor(x0 / 4),
      by0 = Math.floor(y0 / 4),
      bx1 = Math.floor(x1 / 4),
      by1 = Math.floor(y1 / 4)
    const blocks = (bx1 - bx0 + 1) * (by1 - by0 + 1)
    if (blocks > 64) {
      return refuse(
        422,
        `The area is too large: ${blocks} blocks, the limit is 64 (about a 1.5 km square). Download a smaller area.`
      )
    }
    if (this.imageryJob.state === 'running')
      return refuse(409, 'An imagery download is already running.', null)
    this.imageryJob = {
      state: 'running',
      blocks_total: blocks,
      blocks_done: 0,
      tiles_written: 0,
      error: null,
      started_at: new Date().toISOString(),
      finished_at: null,
      bbox: box,
    }
    // The job finishes on the status poll after next (see advanceImagery).
    this.imageryPending = { bx0, by0, bx1, by1, blocks, bbox: box }
    return [202, { job: this.imageryJob }]
  }

  private imageryPending: any = null

  /** One step of the running download per status read, as a poll would see it. */
  private advanceImagery() {
    const pending = this.imageryPending
    if (!pending || this.imageryJob.state !== 'running') return
    if (this.imageryJob.blocks_done < pending.blocks && !this.imageryFailure) {
      this.imageryJob = {
        ...this.imageryJob,
        blocks_done: pending.blocks,
        tiles_written: pending.blocks * 16,
      }
      return
    }
    this.imageryPending = null
    const finished_at = new Date().toISOString()
    if (this.imageryFailure) {
      this.imageryJob = {
        ...this.imageryJob,
        state: 'failed',
        error: this.imageryFailure,
        finished_at,
      }
      this.imageryFailure = null
      return
    }
    const [west, north] = MockBackend.tileLonLat(pending.bx0 * 4, pending.by0 * 4)
    const [east, south] = MockBackend.tileLonLat((pending.bx1 + 1) * 4, (pending.by1 + 1) * 4)
    this.imageryRegions.push({
      id: `region-${this.imageryRegions.length + 1}`,
      bbox: [west, south, east, north],
      requested_bbox: pending.bbox,
      zoom: 19,
      tiles: pending.blocks * 16,
      bytes: pending.blocks * 16 * 14_000,
      downloaded_at: finished_at,
      source: 'usgs-naip',
    })
    this.imageryJob = { ...this.imageryJob, state: 'done', finished_at }
  }

  /** Tiles: USGS and the other open sources answer a blank tile; local tiles exist only inside a region. */
  private async routeTiles(page: Page) {
    // 1 x 1 transparent PNG: enough for Leaflet to count the tile as loaded.
    const blank = Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==',
      'base64'
    )
    const tile = (route: Route) =>
      route.fulfill({ status: 200, contentType: 'image/png', body: blank })
    await page.route('https://basemap.nationalmap.gov/**', (route, request) => {
      this.tileRequests.usgs.push(request.url())
      return tile(route)
    })
    await page.route(
      /^https:\/\/[a-c]\.tile\.(openstreetmap|opentopomap)\.org\//,
      (route, request) => {
        this.tileRequests.other.push(request.url())
        return tile(route)
      }
    )
    await page.route('**/map-tiles/**', (route, request) => {
      this.tileRequests.local.push(request.url())
      const m = /\/map-tiles\/naip\/19\/(\d+)\/(\d+)\.jpg$/.exec(new URL(request.url()).pathname)
      if (!m) return route.fulfill({ status: 404 })
      const [lon, lat] = MockBackend.tileLonLat(Number(m[1]) + 0.5, Number(m[2]) + 0.5)
      const held = this.imageryRegions.some(
        (r) => lon >= r.bbox[0] && lon <= r.bbox[2] && lat >= r.bbox[1] && lat <= r.bbox[3]
      )
      return held ? tile(route) : route.fulfill({ status: 404 })
    })
  }

  /** Seed a region as if it had been downloaded earlier. */
  public seedImageryRegion(bbox: [number, number, number, number]) {
    this.imageryRegions.push({
      id: `region-${this.imageryRegions.length + 1}`,
      bbox,
      requested_bbox: bbox,
      zoom: 19,
      tiles: 64,
      bytes: 64 * 14_000,
      downloaded_at: '2026-11-22T10:00:00+00:00',
      source: 'usgs-naip',
    })
  }

  /** When set, POST /tractor/emergency-stop fails with this HTTP status. */
  private emergencyStopFailure: number | null = null

  public readonly emergencyCalls: any[] = []

  public readonly clearCalls: any[] = []

  /** The zero-turn mower behind /api/v2/tractor/*, /status and the mission routes. */
  public readonly tractor = new TractorSim(
    this.emergencyCalls,
    this.clearCalls,
    () => this.emergencyStopFailure
  )

  /** /schedules/* (mock-schedules.ts): answers every page's due-reminder poll. */
  public readonly schedules = this.use(
    new MockSchedules(
      () => this.tractor.jobs,
      () => ({ ...this.weatherSnapshot, timestamp: '' })
    )
  )

  /** /history/jobs (mock-history.ts). */
  public readonly history = this.use(new MockHistory())

  /** Coverage patterns and the read-only plan preview, computed from the saved map. */
  public readonly coverage = this.use(new MockCoverage(() => this.savedMap))

  /** GPS policy and the settings schema. */
  public readonly settingsExtra = this.use(new MockSettingsExtra())

  /** Diagnostics summary and the log viewer (fixed file ids only). */
  public readonly diagnostics = this.use(new MockDiagnostics())

  /** Teach-and-repeat: a spec feeds position samples; saved zones land in the saved map. */
  public readonly teach = this.use(new MockTeach(() => this.savedMap))

  /** The AI page's read-only status routes (detectors, cut line, Thor link and uploads), shipped state by default. */
  public readonly ai = this.use(new MockAi())

  /** GET /api/v2/ops/inventory (the AI and ops pages): a fresh Pi by default. */
  public readonly ops = this.use(new MockOps())

  /** GET /api/v2/recording/sessions (the ops page): none recorded by default. */
  public readonly recording = this.use(new MockRecording())

  /** GET /sensors/imu/status: what the SIM backend answers; a spec sets `.status` to the Alta's stream. */
  public readonly imu = this.use(new MockImu())

  // --- dual-controller status (plan/2026-11-22-alignment/05-controller-api.md) ----
  // The payloads are the document's own examples; a test patches them or swaps the situation.
  /** What GET /controllers and the telemetry.controllers topic carry. null: the route answers {}. */
  public controllers: any = controllersExample('sim-ok')

  /** When set, GET /controllers answers this HTTP status instead of the payload. */
  private controllersFailure: number | null = null

  /** When set, POST /controllers/rearm refuses with this status and detail. */
  public rearmRefusal: { status: number; detail: string } | null = null

  public readonly rearmCalls: any[] = []

  /** What GET /power/channels answers (the document's simulation example by default). */
  public power: any = powerExamples()[0]

  private powerFailure: number | null = null

  private controllersFeed = true

  public lastSavedConfiguration: any = null

  public readonly trainingRequests: any[] = []

  /** The USB stereo camera behind /api/v2/camera/stereo/* (a spec sets its state and picture). */
  public readonly stereo = new MockStereo()

  /** Requests no route here answers (they get a 404, as the backend would give). */
  public readonly unknownRequests: string[] = []

  setWebSocketScript(script: WebSocketScriptEntry[]) {
    this.wsScript = script
  }

  setTelemetry(telemetry: any) {
    this.telemetryState = { ...this.telemetryState, ...telemetry }
  }

  setDashboardStatus(status: any) {
    this.dashboardStatus = { ...this.dashboardStatus, ...status }
  }

  setControllers(situation: 'sim-ok' | 'unconfigured' | 'peer-lost' | any) {
    this.controllers =
      typeof situation === 'string'
        ? controllersExample(situation as 'sim-ok' | 'unconfigured' | 'peer-lost')
        : situation
  }

  setControllersFailure(status: number | null) {
    this.controllersFailure = status
  }

  setPower(power: any) {
    this.power = power
  }

  setPowerFailure(status: number | null) {
    this.powerFailure = status
  }

  /** The telemetry.controllers topic goes quiet (the page must then show stale). */
  silenceControllersFeed() {
    this.controllersFeed = false
  }

  /**
   * The payload as the backend would build it now: the same body, a fresh timestamp. With its
   * fraction of a second, like the backend's: the page orders the topic against a re-arm by it.
   */
  private controllersNow() {
    if (!this.controllers) return null
    return { ...this.controllers, timestamp: new Date().toISOString() }
  }

  setTractorState(partial: Record<string, unknown>) {
    this.tractor.set(partial)
  }

  setEmergencyStopFailure(status: number | null) {
    this.emergencyStopFailure = status
  }

  setMapSettings(partial: Partial<(typeof this.settingsState)['maps']>) {
    this.settingsState.maps = { ...this.settingsState.maps, ...partial }
  }

  /** Seed a settings store as an older page (or a config file) left it, secrets included. */
  seedSettings(group: 'system' | 'security' | 'remote' | 'maps', partial: Record<string, unknown>) {
    this.settingsState[group] = { ...this.settingsState[group], ...partial } as any
  }

  /** What the store holds, unmasked: only a test may look. */
  storedSettings(group: 'system' | 'security' | 'remote' | 'maps'): Record<string, any> {
    return this.settingsState[group]
  }

  async attach(page: Page) {
    await page.addInitScript(
      (script) => {
        class FakeWebSocket {
          public onopen: ((event: any) => void) | null = null
          public onmessage: ((event: { data: string }) => void) | null = null
          public onclose: ((event: any) => void) | null = null
          public onerror: ((event: any) => void) | null = null
          public readyState = 0
          private readonly recordedMessages: string[] = []
          public readonly url: string
          private pendingMessages: Array<{ topic?: string; payload: string; delay: number }>

          constructor(url: string) {
            this.url = url
            this.pendingMessages = []
            const registry = (window as any).__FAKE_WEBSOCKETS__ || []
            registry.push(this)
            ;(window as any).__FAKE_WEBSOCKETS__ = registry
            setTimeout(() => {
              this.readyState = 1
              // Queue topic messages BEFORE onopen: the app subscribes inside
              // onopen, and send() releases what is queued for that topic.
              const immediate: Array<{ payload: string; delay: number }> = []
              for (const entry of script.messages) {
                const payload = JSON.stringify(entry.message)
                const delay = entry.delayMs ?? 0
                const topic = (entry.message as any)?.topic
                const event = (entry.message as any)?.event
                if (
                  !topic ||
                  event === 'connection.established' ||
                  event === 'subscription.confirmed'
                ) {
                  immediate.push({ payload, delay })
                } else {
                  this.pendingMessages.push({ topic, payload, delay })
                }
              }
              this.onopen?.({ target: this })
              for (const entry of immediate) this.dispatch(entry.payload, entry.delay)
            }, script.handshakeDelayMs)
          }

          send(payload: string) {
            this.recordedMessages.push(payload)
            try {
              const parsed = JSON.parse(payload)
              if (parsed?.type === 'ping') {
                setTimeout(() => {
                  this.onmessage?.({ data: JSON.stringify({ event: 'pong' }) })
                }, 10)
              }
              if (parsed?.type === 'subscribe') {
                const topic = parsed.topic
                const remaining: Array<{ topic?: string; payload: string; delay: number }> = []
                for (const entry of this.pendingMessages) {
                  if (!topic || entry.topic === topic) {
                    this.dispatch(entry.payload, entry.delay)
                  } else {
                    remaining.push(entry)
                  }
                }
                this.pendingMessages = remaining
              }
            } catch (error) {
              console.warn('FakeWebSocket failed to parse payload', error)
            }
          }

          close() {
            this.readyState = 3
            this.onclose?.({})
          }

          get sentMessages() {
            return this.recordedMessages
          }

          private dispatch(payload: string, delay: number) {
            setTimeout(() => {
              this.onmessage?.({ data: payload })
            }, delay)
          }
        }

        (FakeWebSocket as any).OPEN = 1
        ;(window as any).WebSocket = FakeWebSocket
      },
      { messages: this.wsScript, handshakeDelayMs: 25 }
    )

    await page.route('**/api/**', (route, request) => this.handleRequest(route, request))
    await this.routeTiles(page)
    this.startTractorTicker(page)
    this.startControllersTicker(page)
  }

  /** The hub sends telemetry.controllers once a second whatever cadence the client set. */
  private startControllersTicker(page: Page) {
    const timer = setInterval(() => {
      const data = this.controllersNow()
      if (!this.controllersFeed || !data) return
      const frame = JSON.stringify({
        event: 'telemetry.data',
        topic: 'telemetry.controllers',
        timestamp: new Date().toISOString(),
        data,
      })
      page
        .evaluate((payload) => {
          for (const ws of (window as any).__FAKE_WEBSOCKETS__ ?? []) {
            if (ws.readyState === 1) ws.onmessage?.({ data: payload })
          }
        }, frame)
        .catch(() => undefined)
    }, 1000)
    page.on('close', () => clearInterval(timer))
  }

  /**
   * The backend broadcasts telemetry.tractor at telemetry cadence, and the page
   * treats a silent feed as a stale link. The fake socket only replays a script
   * once, so push the live simulated state into the page every 400 ms.
   */
  private startTractorTicker(page: Page) {
    const timer = setInterval(() => {
      const frame = JSON.stringify({
        event: 'telemetry.data',
        topic: 'telemetry.tractor',
        timestamp: new Date().toISOString(),
        data: { tractor: this.tractor.snapshot(), source: 'hardware' },
      })
      page
        .evaluate((payload) => {
          for (const ws of (window as any).__FAKE_WEBSOCKETS__ ?? []) {
            if (ws.readyState === 1) ws.onmessage?.({ data: payload })
          }
        }, frame)
        .catch(() => undefined)
    }, 400)
    page.on('close', () => clearInterval(timer))
  }

  /** Stop the simulated feed: the page then sees a stale link. */
  silenceTractorFeed(page: Page) {
    return page.evaluate(() => {
      const w = window as any
      w.__FAKE_WEBSOCKETS__ = []
    })
  }

  getRequests(): MockRequestLogEntry[] {
    return [...this.requestLog]
  }

  private async handleRequest(route: Route, request: Request) {
    const { pathname } = new URL(request.url())
    const method = request.method().toUpperCase() as HttpMethod

    const body = await this.safeParseBody(request)
    this.requestLog.push({ method, path: pathname, body })

    const respond = (status: number, payload: unknown) =>
      route.fulfill({ status, headers: jsonHeaders, body: JSON.stringify(payload) })

    // Authentication
    if (method === 'POST' && pathname === '/api/v2/auth/login') {
      if (body?.username === 'admin' && body?.password === 'admin') {
        return respond(200, {
          access_token: 'test-token',
          expires_in: 3600,
          user: { id: 'user-1', username: 'admin', role: 'admin' },
        })
      }
      return respond(401, { detail: 'Invalid credentials' })
    }

    if (method === 'POST' && pathname === '/api/v2/auth/logout') {
      return respond(200, { ok: true })
    }

    if (method === 'POST' && pathname === '/api/v2/auth/refresh') {
      return respond(200, { access_token: 'test-token', expires_in: 3600 })
    }

    if (method === 'GET' && pathname === '/api/v2/auth/profile') {
      return respond(200, { id: 'user-1', username: 'admin', role: 'admin' })
    }

    // Pages swept in F2b: RTK, telemetry stream, AI, settings profile. Plausible values, not recorded ones.
    if (method === 'GET' && pathname === '/api/v2/sensors/gps/rtk/diagnostics') {
      return respond(200, {
        ntrip: {
          enabled: true,
          connected: true,
          host: 'caster.example.net',
          port: 2101,
          mountpoint: 'MOUNT0',
          serial_device: '/dev/ttyAMA0',
          baudrate: 115200,
          gga_configured: true,
          gga_interval_s: 10,
          total_bytes_forwarded: 482113,
          approx_rate_bps: 812,
          last_forward_age_s: 0.8,
        },
        gps: {
          mode: 'lc29h_uart',
          reading: {
            latitude: 37.7749,
            longitude: -122.4194,
            altitude: 18.4,
            accuracy: 0.02,
            heading: null,
            speed: null,
            satellites: 14,
            hdop: 0.9,
            mode: 'lc29h_uart',
            rtk_status: 'RTK_FIXED',
            timestamp: new Date().toISOString(),
          },
          last_hdop: 0.9,
          rtk_status: 'RTK_FIXED',
          satellites: 14,
          nmea: {
            GGA: '$GNGGA,120000.00,3746.494,N,12225.164,W,4,14,0.9,18.4,M,-25.0,M,0.8,0000*5A',
          },
        },
        hardware: { gps_type: 'LC29H-DA', gps_ntrip_enabled: true },
      })
    }

    // The project's own base station probe (backend/src/api/routers/rtk_base.py). The mock mower has no
    // RTK_BASE_ADDR, so this is the route's own "not configured" answer.
    if (method === 'GET' && pathname === '/api/v2/rtk/base') {
      return respond(200, {
        configured: false,
        address: null,
        port: null,
        reachable: false,
        rtcm_age_s: null,
        message_types: [],
      })
    }

    // The per-component health table: {items, latency_summary_ms, next_since}. No sensor values in it.
    if (method === 'GET' && pathname === '/api/v2/telemetry/stream') {
      const now = Date.now()
      const at = (agoS: number) => new Date(now - agoS * 1000).toISOString()
      const row = (component_id: string, agoS: number, status: string, latency_ms: number) => ({
        timestamp: at(agoS),
        component_id,
        latency_ms,
        status,
        metadata: {
          rtk_fix: 'fallback',
          rtk_fallback_reason: 'SIMULATED',
          rtk_status_message: 'RTK fallback active',
          orientation: { type: 'euler', roll: 0, pitch: 0, yaw: 0 },
        },
      })
      const items = [
        row('power', 0.3, 'healthy', 70),
        row('gps', 0.4, 'healthy', 80),
        row('imu', 42, 'warning', 140),
        row('power', 5, 'healthy', 90),
      ]
      return respond(200, {
        items,
        latency_summary_ms: { avg: 95, min: 70, max: 140 },
        next_since: items[items.length - 1].timestamp,
      })
    }

    if (method === 'GET' && pathname === '/api/v2/ai/status') {
      return respond(200, {
        enabled: false,
        mode: 'manual',
        model_loaded: false,
        last_prediction: null,
        prediction_age_ms: 0,
        hailo_available: false,
        hailo_temperature: null,
        using_hardware: false,
        safety_engaged: false,
        safety_reason: null,
        success_rate: 0,
        avg_latency_ms: 0,
        current_fps: 0,
      })
    }
    if (method === 'GET' && pathname === '/api/v2/ai/metrics') {
      return respond(200, {
        total_inferences: 0,
        successful_inferences: 0,
        failed_inferences: 0,
        safety_overrides: 0,
        avg_inference_time_ms: 0,
        min_inference_time_ms: 0,
        max_inference_time_ms: 0,
        avg_total_time_ms: 0,
        inferences_per_second: 0,
        target_fps: 10,
        meets_target_fps: false,
        success_rate: 0,
        high_confidence_count: 0,
        medium_confidence_count: 0,
        low_confidence_count: 0,
        uncertain_count: 0,
        avg_confidence: 0,
        model_name: 'none',
        model_version: '0',
        hardware_accelerated: false,
      })
    }
    if (method === 'GET' && pathname === '/api/v2/ai/health') {
      return respond(200, {
        healthy: true,
        service: 'ai',
        initialized: true,
        running: false,
        enabled: false,
        model_loaded: false,
        hardware_available: false,
        message: 'ok',
      })
    }
    if (method === 'GET' && pathname === '/api/v2/settings') {
      const telemetry = { cadence_hz: 5, latency_targets: { pi5_ms: 250, pi4b_ms: 350 } }
      return respond(200, {
        profile_version: '1.0.0',
        hardware: { platform: 'pi5', ai_accelerator: 'hailo8l' },
        network: { hostname: 'lawnberry.local', backend_port: 8081 },
        telemetry,
        simulation_mode: true,
        ai_acceleration: 'hailo8l',
        branding_checksum: '0'.repeat(64),
        categories: {
          telemetry,
          control: {},
          maps: maskSecrets(this.settingsState.maps),
          camera: {},
          ai: { acceleration: 'hailo8l' },
          system: { simulation_mode: true },
        },
      })
    }

    // Dual-controller status and INA3221 channels
    if (method === 'GET' && pathname === '/api/v2/controllers') {
      if (this.controllersFailure)
        return respond(this.controllersFailure, { detail: 'controller link service unavailable' })
      return respond(200, this.controllersNow() ?? {})
    }

    if (method === 'POST' && pathname === '/api/v2/controllers/rearm') {
      this.rearmCalls.push(body)
      if (body?.operator_confirmed !== true)
        return respond(400, { detail: 'operator_confirmed must be true' })
      if (this.rearmRefusal)
        return respond(this.rearmRefusal.status, { detail: this.rearmRefusal.detail })
      const c = this.controllers
      if (c?.failover?.state === 'fault_latched') {
        this.controllers = {
          ...c,
          failover: {
            ...c.failover,
            state: 'peer_validated',
            reason: null,
            rearm_required: false,
            detail: 'Two-way heartbeat established with the peer.',
          },
          peer: {
            ...c.peer,
            status: 'ok',
            last_seen_age_ms: 0,
            missed_heartbeats: 0,
            detail: null,
          },
        }
      }
      return respond(200, this.controllersNow() ?? {})
    }

    if (method === 'GET' && pathname === '/api/v2/power/channels') {
      if (this.powerFailure)
        return respond(this.powerFailure, { detail: 'power channels unavailable' })
      return respond(200, {
        ...this.power,
        timestamp: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
      })
    }

    // Dashboard
    if (method === 'GET' && pathname === '/api/v2/dashboard/status') {
      const safety_status = {
        emergency_stop_active: !!this.tractor.state.emergency_stop_active,
        tilt_detected: false,
        obstacle_detected: false,
        blade_safety_ok: !this.tractor.state.emergency_stop_active,
        safety_interlocks: [] as string[],
      }
      return respond(200, {
        ...this.dashboardStatus,
        safety_status,
        last_updated: new Date().toISOString(),
      })
    }

    if (method === 'GET' && pathname === '/api/v2/dashboard/telemetry') {
      const timestamp = new Date().toISOString()
      return respond(200, {
        timestamp,
        ...this.telemetryState,
        power: { ...this.telemetryState.power, timestamp },
      })
    }

    if (method === 'GET' && pathname === '/api/v2/weather/current') {
      return respond(200, this.weatherNow())
    }

    // Settings API
    if (method === 'GET' && pathname === '/api/v2/settings/system') {
      return respond(200, maskSecrets(this.settingsState.system))
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/system') {
      const kept = keepSecrets(this.settingsState.system, body)
      const refused = settingsRejection('system', kept)
      if (refused) return respond(422, refused)
      this.settingsState.system = mergeSystem(this.settingsState.system, kept) as any
      return respond(200, maskSecrets(this.settingsState.system))
    }

    if (method === 'GET' && pathname === '/api/v2/settings/security') {
      return respond(200, maskSecrets(this.settingsState.security))
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/security') {
      // keep_secrets runs first, then the validation (settings.py _put_group).
      const kept = keepSecrets(this.settingsState.security, body)
      const refused = settingsRejection('security', kept)
      if (refused) return respond(422, refused)
      this.settingsState.security = { ...this.settingsState.security, ...kept } as any
      return respond(200, maskSecrets(this.settingsState.security))
    }

    if (method === 'GET' && pathname === '/api/v2/settings/remote-access') {
      return respond(200, maskSecrets(this.settingsState.remote))
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/remote-access') {
      // keep_secrets runs first, then the validation (settings.py _put_group).
      const kept = keepSecrets(this.settingsState.remote, body)
      const refused = settingsRejection('remote_access', kept)
      if (refused) return respond(422, refused)
      this.settingsState.remote = { ...this.settingsState.remote, ...kept } as any
      return respond(200, maskSecrets(this.settingsState.remote))
    }

    if (method === 'GET' && pathname === '/api/v2/map/imagery') {
      this.advanceImagery()
      return respond(200, this.imageryStatus())
    }
    if (method === 'POST' && pathname === '/api/v2/map/imagery/download') {
      const [status, payload] = this.startImageryDownload(body)
      return respond(status, payload)
    }

    if (method === 'GET' && pathname === '/api/v2/settings/maps') {
      return respond(200, maskSecrets(this.settingsState.maps))
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/maps') {
      // keep_secrets runs first, then the validation (settings.py _put_group).
      const kept = keepSecrets(this.settingsState.maps, body)
      const refused = settingsRejection('maps', kept)
      if (refused) return respond(422, refused)
      this.settingsState.maps = { ...this.settingsState.maps, ...kept } as any
      return respond(200, maskSecrets(this.settingsState.maps))
    }

    // Zero-turn mower, safety status and missions: see tractor-sim.ts.
    const sim = this.tractor.handle(method, pathname, body)
    if (sim)
      return sim.status === 204 ? route.fulfill({ status: 204 }) : respond(sim.status, sim.payload)

    const stereo = this.stereo.answer(method, pathname, new URL(request.url()).searchParams)
    if (stereo) return route.fulfill(stereo)

    if (method === 'POST' && pathname === '/api/v2/camera/start') {
      return respond(200, { started: true })
    }

    if (method === 'GET' && pathname === '/api/v2/camera/status') {
      return respond(200, {
        active: true,
        mode: 'rtsp',
        fps: 20,
        client_count: 1,
        last_frame: new Date().toISOString(),
      })
    }

    if (method === 'GET' && pathname === '/api/v2/camera/frame') {
      return respond(200, {
        frame_url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB',
        capture_ts: new Date().toISOString(),
      })
    }

    if (method === 'GET' && pathname === '/api/v2/ai/datasets') {
      return respond(200, [
        { id: 'grass-detection', name: 'Grass Detection', label_count: 420 },
        { id: 'obstacle-detection', name: 'Obstacle Detection', label_count: 128 },
      ])
    }

    if (method === 'POST' && /^\/api\/v2\/ai\/datasets\/[^/]+\/export$/.test(pathname)) {
      this.trainingRequests.push({ type: 'export', payload: body })
      return respond(202, {
        export_id: `exp-${Date.now()}`,
        status: 'started',
        format: body?.format,
      })
    }

    if (pathname === '/api/v2/map/configuration' && method === 'GET') {
      const provider = this.mapEnvelope.provider ?? 'google-maps'
      return respond(200, {
        ...this.mapEnvelope,
        updated_at: this.mapEnvelope.updated_at ?? new Date().toISOString(),
        fallback: { active: false, reason: null, provider },
      })
    }

    if (pathname === '/api/v2/map/configuration' && method === 'PUT') {
      this.lastSavedConfiguration = body
      const updated_at = new Date().toISOString()
      // Only this allowlist of top-level keys is kept (backend/src/api/routers/maps.py).
      const kept: any = { updated_at }
      for (const key of [
        'zones',
        'markers',
        'boundaries',
        'exclusion_zones',
        'provider',
        'updated_by',
      ]) {
        if (body && key in body) kept[key] = body[key]
      }
      this.mapEnvelope = { updated_by: 'system', ...kept }
      return respond(200, { status: 'accepted', updated_at })
    }

    // AI control and maintenance, as the SIM backend answers them.
    if (method === 'POST' && pathname === '/api/v2/ai/enable') {
      return respond(200, {
        success: true,
        enabled: true,
        mode: 'ai_autonomous',
        message: 'AI control enabled successfully',
      })
    }
    if (method === 'POST' && pathname === '/api/v2/ai/disable') {
      return respond(200, {
        success: true,
        enabled: false,
        mode: 'manual',
        message: 'AI control disabled - manual mode active',
      })
    }
    if (method === 'POST' && pathname === '/api/v2/ai/metrics/reset') {
      return respond(200, { success: true, message: 'Metrics reset successfully' })
    }
    if (method === 'POST' && pathname === '/api/v2/ai/model') {
      return respond(404, { detail: `Model file not found: ${body?.model_path ?? ''}` })
    }
    if (method === 'POST' && pathname === '/api/v2/maintenance/imu/calibrate') {
      return respond(200, {
        status: 'simulated',
        calibration_status: 'fully_calibrated',
        calibration_score: 3,
        steps: [],
        timestamp: new Date().toISOString(),
        started_at: null,
        notes: 'SIM_MODE enabled; returning canned calibration result.',
      })
    }
    if (method === 'GET' && pathname === '/api/v2/telemetry/export') {
      return route.fulfill({
        status: 200,
        headers: { 'content-type': 'text/csv; charset=utf-8' },
        body: 'timestamp,component,value,status,latency_ms,battery_channel\r\n',
      })
    }
    // docs/list is empty here, so no document exists.
    if (
      method === 'GET' &&
      pathname.startsWith('/api/v2/docs/') &&
      pathname !== '/api/v2/docs/list'
    ) {
      return respond(404, { detail: 'Document not found' })
    }

    // Small reads the pages make on load.
    if (method === 'GET' && pathname === '/api/v2/system/timezone') {
      return respond(200, { timezone: 'UTC', source: 'default' })
    }
    if (method === 'GET' && pathname === '/api/v2/weather/planning-advice') {
      const w = this.weatherNow()
      const advice =
        w.temperature_c == null || w.humidity_percent == null
          ? { advice: 'insufficient-data', reasons: ['no-sensor-data'] }
          : { advice: 'proceed', reasons: [] }
      return respond(200, { ...advice, available: w.available, simulated: w.simulated })
    }
    if (method === 'GET' && pathname === '/api/v2/maintenance/imu/calibrate') {
      return respond(200, { in_progress: false, last_result: null })
    }
    if (method === 'GET' && pathname === '/api/v2/docs/list') {
      return respond(200, [])
    }

    for (const feature of this.features) {
      const answer = feature.handle(method, pathname, body, new URL(request.url()).searchParams)
      if (answer) {
        return answer.status === 204
          ? route.fulfill({ status: 204 })
          : respond(answer.status, answer.payload)
      }
    }

    // Anything else is not modelled here. Most such paths do not exist on the backend
    // either (FastAPI answers 404, and so does this); estop-shell.spec.ts fails when a
    // page asks for one that is not on its list of known-absent routes.
    this.unknownRequests.push(`${method} ${pathname}`)
    return respond(404, { detail: 'Not Found' })
  }

  private async safeParseBody(request: Request) {
    if (request.method() === 'GET' || request.method() === 'HEAD') {
      return undefined
    }
    const raw = await request.postData()
    if (!raw) return undefined
    try {
      return JSON.parse(raw)
    } catch {
      return raw
    }
  }
}
