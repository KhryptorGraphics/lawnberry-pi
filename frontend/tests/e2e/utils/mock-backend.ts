import type { Page, Request, Route } from '@playwright/test'
import { TractorSim } from './tractor-sim'
import { controllersExample, powerExamples } from '../../unit/helpers/controllersFixtures'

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

  private wsScript: WebSocketScriptEntry[] = []

  private mapConfiguration: any = {
    config_id: 'default',
    config_version: 1,
    provider: 'osm',
    provider_metadata: {},
    boundary_zone: null,
    exclusion_zones: [] as any[],
    mowing_zones: [] as any[],
    markers: [] as any[],
    center_point: { latitude: 37.7749, longitude: -122.4194 },
    zoom_level: 18,
    map_rotation_deg: 0,
    validation_errors: [] as string[],
    last_modified: new Date().toISOString(),
    created_at: new Date().toISOString(),
  }

  private telemetryState: any = {
    battery: {
      percentage: 87.5,
      voltage: 12.6,
    },
    position: {
      latitude: 37.7749,
      longitude: -122.4194,
      accuracy: 0.7,
      hdop: 0.9,
      satellites: 14,
      rtk_status: 'FIX',
      speed: 0.6,
    },
    environmental: {
      temperature_c: 24.2,
      humidity_percent: 55.1,
      pressure_hpa: 1007.3,
      altitude_m: 18.4,
    },
    tof: {
      left: { distance_mm: 320, status: 'valid' },
      right: { distance_mm: 340, status: 'valid' },
    },
    imu: {
      calibration: 3,
      calibration_status: 'good',
    },
    motor_status: 'running',
    telemetry_source: 'hardware',
    safety_state: 'nominal',
  }

  private dashboardStatus = {
    status: 'Active',
    uptime: '2h 15m',
  }

  private weatherSnapshot = {
    temperature_c: 24.5,
    humidity_percent: 58,
    wind_speed_mps: 2.1,
    condition: 'Sunny',
    source: 'simulated',
    ts: new Date().toISOString(),
  }

  private settingsState = {
    system: {
      device_name: 'LawnBerry Pi',
      timezone: 'UTC',
      ui: { unit_system: 'metric' },
      debug_mode: false,
    },
    security: {
      auth_level: 'password',
      session_timeout_minutes: 15,
      require_https: false,
      auto_lock_manual_control: true,
    },
    remote: {
      method: 'none',
      enabled: false,
      cloudflare_token: '',
      ngrok_token: '',
      custom_domain: '',
      auto_tls: false,
    },
    maps: {
      provider: 'osm',
      google_api_key: '',
      google_billing_warnings: true,
      style: 'standard',
    },
    gps: {
      gps_loss_policy: 'stop',
      dead_reckoning_duration_minutes: 2,
      reduced_speed_factor: 0.5,
      accuracy_threshold_meters: 2,
    },
  }

  /** When set, POST /tractor/emergency-stop fails with this HTTP status. */
  private emergencyStopFailure: number | null = null

  private trainingDataset = {
    totals: {
      images: 1247,
      labeled: 892,
      dataset_bytes: 245.7 * 1024 * 1024,
      accuracy: 94.2,
    },
    categories: [
      { name: 'grass', count: 456, labeled: 398 },
      { name: 'obstacles', count: 234, labeled: 187 },
    ],
  }

  public readonly emergencyCalls: any[] = []

  public readonly clearCalls: any[] = []

  /** The zero-turn mower behind /api/v2/tractor/*, /status and the mission routes. */
  public readonly tractor = new TractorSim(this.emergencyCalls, this.clearCalls, () => this.emergencyStopFailure)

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

  private applyMapEnvelope(env: any) {
    const zones = Array.isArray(env?.zones) ? env.zones : []
    const decodePolygon = (geometry: any) => {
      const coordinates = geometry?.coordinates?.[0]
      if (!Array.isArray(coordinates)) return []
      return coordinates
        .filter((pair: any) => Array.isArray(pair) && pair.length >= 2)
        .map(([lng, lat]: [number, number]) => ({ latitude: lat, longitude: lng }))
        .filter((point: any, index: number, arr: any[]) => {
          if (!point) return false
          // Drop duplicated closing coordinate if present
          if (index === arr.length - 1 && arr.length > 1) {
            const first = arr[0]
            return !(
              Math.abs(first.latitude - point.latitude) < 1e-12 &&
              Math.abs(first.longitude - point.longitude) < 1e-12
            )
          }
          return true
        })
    }

    const buildZone = (zone: any) => ({
      id: zone?.zone_id ?? zone?.name ?? `${zone?.zone_type ?? 'zone'}-${Date.now()}`,
      name: zone?.name ?? zone?.zone_id ?? 'Zone',
      zone_type: zone?.zone_type ?? 'mow',
      polygon: decodePolygon(zone?.geometry),
    })

    const boundaryZone = zones.find((z: any) => z?.zone_type === 'boundary')
    this.mapConfiguration.boundary_zone = boundaryZone ? buildZone(boundaryZone) : null

    this.mapConfiguration.exclusion_zones = zones
      .filter((z: any) => z?.zone_type === 'exclusion')
      .map(buildZone)

    this.mapConfiguration.mowing_zones = zones
      .filter((z: any) => z?.zone_type === 'mow')
      .map(buildZone)

    if (typeof env?.provider === 'string') {
      this.mapConfiguration.provider = env.provider === 'google-maps' ? 'google' : env.provider
    }

    if (Array.isArray(env?.markers)) {
      this.mapConfiguration.markers = env.markers.map((marker: any) => ({
        marker_id: marker?.marker_id ?? `marker-${Date.now()}`,
        marker_type: marker?.marker_type ?? 'custom',
        position: {
          latitude: marker?.position?.latitude ?? 0,
          longitude: marker?.position?.longitude ?? 0,
        },
        label: marker?.label ?? null,
        icon: marker?.icon ?? null,
        metadata: marker?.metadata ?? null,
        schedule: marker?.schedule ?? null,
        is_home: marker?.is_home ?? marker?.marker_type === 'home',
      }))
    }

    this.mapConfiguration.last_modified = new Date().toISOString()
  }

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
      typeof situation === 'string' ? controllersExample(situation as 'sim-ok' | 'unconfigured' | 'peer-lost') : situation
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

  /** The payload as the backend would build it now: the same body, a fresh timestamp. */
  private controllersNow() {
    if (!this.controllers) return null
    return { ...this.controllers, timestamp: new Date().toISOString().replace(/\.\d+Z$/, 'Z') }
  }

  setTractorState(partial: Record<string, unknown>) {
    this.tractor.set(partial)
  }

  setEmergencyStopFailure(status: number | null) {
    this.emergencyStopFailure = status
  }

  setMapConfiguration(partial: Partial<typeof this.mapConfiguration>) {
    this.mapConfiguration = { ...this.mapConfiguration, ...partial }
  }

  setTrainingDataset(summary: any) {
    this.trainingDataset = { ...this.trainingDataset, ...summary }
  }

  setMapSettings(partial: Partial<(typeof this.settingsState)['maps']>) {
    this.settingsState.maps = { ...this.settingsState.maps, ...partial }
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
    const { pathname, searchParams } = new URL(request.url())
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
        ntrip: { enabled: true, connected: true, host: 'caster.example.net', port: 2101, mountpoint: 'MOUNT0', serial_device: '/dev/ttyAMA0', baudrate: 115200, gga_configured: true, gga_interval_s: 10, total_bytes_forwarded: 482113, approx_rate_bps: 812, last_forward_age_s: 0.8 },
        gps: { mode: 'rtk', reading: { latitude: 37.7749, longitude: -122.4194, altitude: 18.4, accuracy: 0.02 }, last_hdop: 0.9, rtk_status: 'RTK_FIXED', satellites: 14, nmea: { GGA: '$GNGGA,120000.00,3746.494,N,12225.164,W,4,14,0.9,18.4,M,-25.0,M,0.8,0000*5A' } },
        hardware: { gps_type: 'LC29H-DA', gps_ntrip_enabled: true },
      })
    }

    if (method === 'GET' && pathname === '/api/v2/telemetry/stream') {
      const now = Date.now()
      const at = (agoS: number) => new Date(now - agoS * 1000).toISOString()
      return respond(200, {
        timestamp: new Date(now).toISOString(),
        count: 3,
        latency_stats: { avg_latency_ms: 120, max_latency_ms: 180, min_latency_ms: 90, stream_count: 3 },
        rtk_status: { fix_type: 'rtk_fixed', status_message: 'RTK fixed', satellites: 14, hdop: 0.9, requires_remediation: false },
        imu_orientation: { roll_deg: 0, pitch_deg: 0, yaw_deg: 0, quaternion_w: 1, quaternion_x: 0, quaternion_y: 0, quaternion_z: 0, calibration_sys: 0, calibration_gyro: 0, calibration_accel: 0, calibration_mag: 0, health_status: 'warning' },
        streams: [
          { timestamp: at(0.4), component_id: 'gps', value: null, status: 'healthy', latency_ms: 80 },
          // The IMU stream is held: its last sample is old, and its card must say so.
          { timestamp: at(42), component_id: 'imu', value: null, status: 'warning', latency_ms: 140 },
          { timestamp: at(0.3), component_id: 'power', value: null, status: 'healthy', latency_ms: 70, power_data: { battery_voltage: 12.6, battery_current: -2.0, battery_power: -25.2, battery_soc_percent: 77, battery_health: 'healthy' } },
        ],
      })
    }

    if (method === 'GET' && pathname === '/api/v2/ai/status') {
      return respond(200, { enabled: false, mode: 'manual', model_loaded: false, last_prediction: null, prediction_age_ms: 0, hailo_available: false, hailo_temperature: null, using_hardware: false, safety_engaged: false, safety_reason: null, success_rate: 0, avg_latency_ms: 0, current_fps: 0 })
    }
    if (method === 'GET' && pathname === '/api/v2/ai/metrics') {
      return respond(200, { total_inferences: 0, successful_inferences: 0, failed_inferences: 0, safety_overrides: 0, avg_inference_time_ms: 0, min_inference_time_ms: 0, max_inference_time_ms: 0, avg_total_time_ms: 0, inferences_per_second: 0, target_fps: 10, meets_target_fps: false, success_rate: 0, high_confidence_count: 0, medium_confidence_count: 0, low_confidence_count: 0, uncertain_count: 0, avg_confidence: 0, model_name: 'none', model_version: '0', hardware_accelerated: false })
    }
    if (method === 'GET' && pathname === '/api/v2/ai/health') {
      return respond(200, { healthy: true, service: 'ai', initialized: true, running: false, enabled: false, model_loaded: false, hardware_available: false, message: 'ok' })
    }
    if (method === 'GET' && pathname === '/api/v2/settings') {
      return respond(200, { profile_version: '1.0.0', hardware: { platform: 'pi5', ai_accelerator: 'hailo8l' }, network: { hostname: 'lawnberry.local', backend_port: 8081 }, telemetry: { cadence_hz: 5, latency_targets: { pi5_ms: 250, pi4b_ms: 350 } }, simulation_mode: false, ai_acceleration: 'hailo8l' })
    }

    // Dual-controller status and INA3221 channels
    if (method === 'GET' && pathname === '/api/v2/controllers') {
      if (this.controllersFailure) return respond(this.controllersFailure, { detail: 'controller link service unavailable' })
      return respond(200, this.controllersNow() ?? {})
    }

    if (method === 'POST' && pathname === '/api/v2/controllers/rearm') {
      this.rearmCalls.push(body)
      if (body?.operator_confirmed !== true) return respond(400, { detail: 'operator_confirmed must be true' })
      if (this.rearmRefusal) return respond(this.rearmRefusal.status, { detail: this.rearmRefusal.detail })
      const c = this.controllers
      if (c?.failover?.state === 'fault_latched') {
        this.controllers = {
          ...c,
          failover: { ...c.failover, state: 'peer_validated', reason: null, rearm_required: false, detail: 'Two-way heartbeat established with the peer.' },
          peer: { ...c.peer, status: 'ok', last_seen_age_ms: 0, missed_heartbeats: 0, detail: null },
        }
      }
      return respond(200, this.controllersNow() ?? {})
    }

    if (method === 'GET' && pathname === '/api/v2/power/channels') {
      if (this.powerFailure) return respond(this.powerFailure, { detail: 'power channels unavailable' })
      return respond(200, { ...this.power, timestamp: new Date().toISOString().replace(/\.\d+Z$/, 'Z') })
    }

    // Dashboard
    if (method === 'GET' && pathname === '/api/v2/dashboard/status') {
      return respond(200, this.dashboardStatus)
    }

    if (method === 'GET' && pathname === '/api/v2/dashboard/telemetry') {
      return respond(200, this.telemetryState)
    }

    if (method === 'GET' && pathname === '/api/v2/weather/current') {
      return respond(200, this.weatherSnapshot)
    }

    // Settings API
    if (method === 'GET' && pathname === '/api/v2/settings/system') {
      return respond(200, this.settingsState.system)
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/system') {
      this.settingsState.system = { ...this.settingsState.system, ...body }
      return respond(200, { ok: true, data: this.settingsState.system })
    }

    if (method === 'GET' && pathname === '/api/v2/settings/security') {
      return respond(200, this.settingsState.security)
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/security') {
      this.settingsState.security = { ...this.settingsState.security, ...body }
      return respond(200, { ok: true })
    }

    if (method === 'GET' && pathname === '/api/v2/settings/remote-access') {
      return respond(200, this.settingsState.remote)
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/remote-access') {
      this.settingsState.remote = { ...this.settingsState.remote, ...body }
      return respond(200, { ok: true })
    }

    if (method === 'GET' && pathname === '/api/v2/settings/maps') {
      return respond(200, this.settingsState.maps)
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/maps') {
      this.settingsState.maps = { ...this.settingsState.maps, ...body }
      return respond(200, { ok: true })
    }

    if (method === 'GET' && pathname === '/api/v2/settings/gps-policy') {
      return respond(200, this.settingsState.gps)
    }

    if (method === 'PUT' && pathname === '/api/v2/settings/gps-policy') {
      this.settingsState.gps = { ...this.settingsState.gps, ...body }
      return respond(200, { ok: true })
    }

    // Zero-turn mower, safety status and missions: see tractor-sim.ts.
    const sim = this.tractor.handle(method, pathname, body)
    if (sim) return respond(sim.status, sim.payload)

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

    if (method === 'GET' && pathname === '/api/v2/training/dataset') {
      return respond(200, this.trainingDataset)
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

    if (method === 'POST' && pathname === '/api/v2/training/start') {
      this.trainingRequests.push({ type: 'start', payload: body })
      return respond(200, { ok: true, job_id: `train-${Date.now()}` })
    }

    if (pathname === '/api/v2/map/configuration' && method === 'GET') {
      const configId = searchParams.get('config_id') ?? 'default'
      return respond(200, { ...this.mapConfiguration, config_id: configId })
    }

    if (pathname === '/api/v2/map/configuration' && method === 'PUT') {
      this.lastSavedConfiguration = body
      this.applyMapEnvelope(body)
      return respond(200, { ok: true })
    }

    if (pathname === '/api/v2/maps/zones' && method === 'POST') {
      this.mapConfiguration.mowing_zones = Array.isArray(body?.polygons)
        ? body.polygons.map((poly: any, idx: number) => ({
            id: poly?.id ?? `zone-${idx}`,
            name: poly?.name ?? `Zone ${idx + 1}`,
            zone_type: 'mow',
            polygon: Array.isArray(poly?.points)
              ? poly.points.map((pt: any) => ({
                  latitude: pt?.lat ?? pt?.latitude,
                  longitude: pt?.lon ?? pt?.longitude,
                }))
              : [],
          }))
        : this.mapConfiguration.mowing_zones
      return respond(200, { ok: true })
    }

    // Default fallback: succeed with empty payload
    return respond(200, {})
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
