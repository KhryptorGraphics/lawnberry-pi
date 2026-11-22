/**
 * A small stand-in for backend/src/services/tractor_service.py and the routes in
 * backend/src/api/routers/tractor.py, for the browser tests. It copies the
 * rules the backend states (interlocks, press-and-hold starter limits, 503 when
 * disabled, 409 on a clear under an active interlock, the rejected-with-reason
 * answers) and nothing more. It is a mock: nothing here was checked against a
 * running backend or the mower.
 */

export interface SimResponse {
  status: number
  payload: unknown
}

const NEUTRAL_EPS = 0.05
const DISABLED_DETAIL = 'Tractor platform is disabled in config/tractor.yaml (enabled: false)'

export interface SimConfig {
  maxCrankS: number
  keepaliveTimeoutS: number
  restS: number
}

export class TractorSim {
  state: Record<string, any> = TractorSim.initial()

  /**
   * Also send the backend state additions (plan/2026-11-22-alignment/06-backend-state-additions.md:
   * interlocks, tilt, engine_state, starter limits). Off by default so the older-backend fallbacks
   * stay under test; the screenshots and the additions specs switch it on.
   */
  additions = false

  config: SimConfig = { maxCrankS: 5, keepaliveTimeoutS: 0.6, restS: 10 }

  /** tilt / obstacle interlocks that block an E-stop clear (409). */
  activeInterlocks: string[] = []

  /** Missions the backend "holds". */
  missions: any[] = []

  missionStatuses: Record<string, any> = {}

  jobs: any[] = []

  /** When set, POST /tractor/clear-emergency answers this HTTP status and detail. */
  clearRefusal: { status: number; detail: string } | null = null

  /** Makes the next blade engage answer 'rejected' with this reason, whatever the state. */
  forcedBladeRefusal: string | null = null

  /** What the mission start does after answering 200: 'running' (default) or 'failed'. */
  missionStartOutcome: 'running' | 'failed' = 'running'

  readonly log: Array<{ at: number; path: string; body: unknown }> = []

  readonly starter = { start: 0, keepalive: 0, stop: 0 }

  private crank: { startedAt: number; lastKeepalive: number; engineBefore: string } | null = null

  private crankEndedAt: number | null = null

  private readonly emergencyCalls: unknown[]

  private readonly clearCalls: unknown[]

  private readonly emergencyFailure: () => number | null

  // No TypeScript parameter properties: the Playwright loader only strips types.
  constructor(
    emergencyCalls: unknown[],
    clearCalls: unknown[],
    emergencyFailure: () => number | null
  ) {
    this.emergencyCalls = emergencyCalls
    this.clearCalls = clearCalls
    this.emergencyFailure = emergencyFailure
  }

  static initial(): Record<string, any> {
    return {
      left_lever: 0,
      right_lever: 0,
      throttle: 0,
      blade_engaged: false,
      engine: 'off',
      enabled: true,
      emergency_stop_active: false,
      authorized: false,
      interlock_reason: null,
      cranking: false,
      crank_id: 0,
      crank_elapsed_s: 0,
      last_crank_s: null,
      crank_end_reason: null,
      last_updated: new Date().toISOString(),
      engine_running: false,
      moving: false,
      reversing: false,
    }
  }

  set(partial: Record<string, unknown>) {
    this.state = { ...this.state, ...partial }
    this.derive()
  }

  /** The state as GET /tractor/state serialises it, with the live crank time. */
  snapshot() {
    this.enforceCrankLimits()
    return {
      ...this.state,
      crank_elapsed_s: this.crank ? (Date.now() - this.crank.startedAt) / 1000 : 0,
      ...(this.additions ? this.additionFields() : {}),
    }
  }

  /** The fields of 06-backend-state-additions.md section 1, from this sim's own state. */
  private additionFields() {
    const s = this.state
    const item = (id: string, label: string, ok: boolean, blocks: string[], detail: string, inactive = false) => ({
      id,
      label,
      state: inactive ? 'inactive' : ok ? 'met' : 'unmet',
      met: !inactive && ok,
      blocks: inactive ? [] : blocks,
      detail,
    })
    const neutral = Math.abs(s.left_lever) <= NEUTRAL_EPS && Math.abs(s.right_lever) <= NEUTRAL_EPS
    return {
      engine_state: s.engine === 'running' ? 'assumed_running' : s.engine === 'starting' ? 'cranking' : 'off',
      engine_run_sensor: false,
      engine_kill_output: false,
      min_crank_s: 0.5,
      max_crank_s: this.config.maxCrankS,
      keepalive_timeout_s: this.config.keepaliveTimeoutS,
      rest_s: this.config.restS,
      rest_remaining_s: 0,
      tilt: {
        source: 'unavailable',
        roll_deg: null,
        pitch_deg: null,
        limit_deg: 30,
        age_s: null,
        tilt_protection_active: false,
        detail: 'tilt sensor not reading \u2014 tilt protection inactive',
      },
      tilt_protection_active: false,
      interlocks: [
        item('platform_enabled', 'Platform enabled', s.enabled !== false, ['levers', 'throttle', 'blade_on', 'starter', 'authorize', 'clear_emergency'], s.enabled !== false ? 'enabled in config/tractor.yaml' : 'disabled in config/tractor.yaml'),
        item('estop_clear', 'E-stop clear', !s.emergency_stop_active, ['levers', 'throttle', 'blade_on', 'starter'], s.emergency_stop_active ? 'emergency stop is latched' : 'no emergency stop is latched'),
        item('authorized', 'Authorised', !!s.authorized, ['blade_on', 'starter'], s.authorized ? 'authorised (the levers and throttle are not gated by this)' : 'not authorised'),
        item('blade_off', 'Blade off', !s.blade_engaged, ['starter'], s.blade_engaged ? 'blade/PTO is engaged' : 'blade/PTO is off'),
        item('levers_neutral', 'Levers neutral', neutral, ['starter'], neutral ? 'both drive levers are neutral' : 'a drive lever is not neutral'),
        item('crank_rest', 'Starter rested', true, ['starter'], 'the starter may be cranked'),
        item('engine_running', 'Engine marked running', s.engine === 'running', ['blade_on'], s.engine === 'running' ? 'engine marked running' : 'engine must be running to engage blade'),
        item('not_reversing', 'Not reversing', !s.reversing, ['blade_on'], s.reversing ? 'in reverse' : 'not in reverse'),
        item('tilt', 'Tilt within limit', true, ['clear_emergency'], 'tilt sensor not reading \u2014 tilt protection inactive', true),
      ],
    }
  }

  private derive() {
    const s = this.state
    s.engine_running = s.engine === 'running'
    const moving = Math.abs(s.left_lever) > NEUTRAL_EPS || Math.abs(s.right_lever) > NEUTRAL_EPS
    s.moving = s.engine_running && moving
    s.reversing = s.left_lever < -NEUTRAL_EPS && s.right_lever < -NEUTRAL_EPS
  }

  private touch() {
    this.state.last_updated = new Date().toISOString()
  }

  private reject(reason: string): SimResponse {
    this.state.interlock_reason = reason
    this.touch()
    return { status: 200, payload: { status: 'rejected', reason } }
  }

  private ok(extra: Record<string, unknown> = {}): SimResponse {
    this.state.interlock_reason = null
    this.touch()
    this.derive()
    return { status: 200, payload: { status: 'ok', ...extra } }
  }

  private disabled(): SimResponse {
    return { status: 503, payload: { detail: DISABLED_DETAIL } }
  }

  // --- starter ---------------------------------------------------------------
  private crankReply() {
    const s = this.state
    return {
      cranking: s.cranking,
      crank_id: s.crank_id,
      crank_elapsed_s: this.crank ? (Date.now() - this.crank.startedAt) / 1000 : 0,
      crank_end_reason: s.crank_end_reason,
      engine: s.engine,
      max_crank_s: this.config.maxCrankS,
      keepalive_timeout_s: this.config.keepaliveTimeoutS,
    }
  }

  private crankBlocker(): string | null {
    const s = this.state
    if (s.emergency_stop_active) return 'emergency stop active'
    if (!s.authorized) return 'motors not authorized'
    if (s.blade_engaged) return 'blade/PTO must be disengaged to start'
    if (Math.abs(s.left_lever) > NEUTRAL_EPS || Math.abs(s.right_lever) > NEUTRAL_EPS) {
      return 'drive levers must be neutral to start'
    }
    return null
  }

  private endCrank(reason: string) {
    if (!this.crank) return
    const elapsed = (Date.now() - this.crank.startedAt) / 1000
    this.crankEndedAt = Date.now()
    this.state.cranking = false
    this.state.crank_end_reason = reason
    this.state.last_crank_s = Math.round(elapsed * 1000) / 1000
    // No engine-run sensor: a release is taken as a start, anything else restores the old state.
    this.state.engine = reason === 'released' ? 'running' : this.crank.engineBefore
    this.crank = null
    this.touch()
    this.derive()
  }

  private enforceCrankLimits() {
    if (!this.crank) return
    const now = Date.now()
    const blocker = this.crankBlocker()
    if (blocker) this.endCrank(this.state.emergency_stop_active ? 'emergency_stop' : 'interlock')
    else if (now - this.crank.startedAt >= this.config.maxCrankS * 1000) this.endCrank('max_time')
    else if (now - this.crank.lastKeepalive >= this.config.keepaliveTimeoutS * 1000)
      this.endCrank('keepalive_timeout')
  }

  // --- routes ----------------------------------------------------------------
  handle(method: string, pathname: string, body: any): SimResponse | null {
    if (pathname === '/api/v2/tractor/state' && method === 'GET') {
      return { status: 200, payload: this.snapshot() }
    }
    if (pathname === '/api/v2/status' && method === 'GET') {
      return {
        status: 200,
        payload: {
          battery_percentage: 80,
          navigation_state: 'idle',
          safety_status: {
            emergency_stop_active: this.state.emergency_stop_active,
            tilt_detected: this.activeInterlocks.includes('tilt_detected'),
            obstacle_detected: this.activeInterlocks.includes('obstacle_detected'),
            blade_safety_ok: !this.state.emergency_stop_active,
            safety_interlocks: this.activeInterlocks,
          },
          motor_status: 'idle',
          last_updated: new Date().toISOString(),
        },
      }
    }
    if (!pathname.startsWith('/api/v2/tractor/') || method !== 'POST')
      return this.handleMissions(method, pathname, body)

    this.log.push({ at: Date.now(), path: pathname, body })
    this.enforceCrankLimits()
    const route = pathname.replace('/api/v2/tractor/', '')
    const s = this.state

    // Safe-direction routes: always accepted, also when disabled.
    if (route === 'emergency-stop') {
      this.emergencyCalls.push({ at: Date.now(), body })
      const fail = this.emergencyFailure()
      if (fail) return { status: fail, payload: { detail: 'mock failure' } }
      this.endCrank('emergency_stop')
      this.parkMissionsForEstop()
      Object.assign(s, {
        emergency_stop_active: true,
        authorized: false,
        blade_engaged: false,
        left_lever: 0,
        right_lever: 0,
        throttle: 0,
        interlock_reason: 'emergency_stop',
      })
      this.touch()
      this.derive()
      return { status: 200, payload: { status: 'emergency_stop', engine: s.engine } }
    }
    if (route === 'revoke') {
      s.authorized = false
      this.endCrank('interlock')
      return { status: 200, payload: { status: 'revoked' } }
    }
    if (route === 'stop-engine') {
      this.endCrank('stop_engine')
      s.blade_engaged = false
      s.engine = 'off'
      return this.ok({ engine: 'off' })
    }
    if (route === 'starter/stop') {
      this.starter.stop += 1
      this.endCrank('released')
      return { status: 200, payload: { status: 'ok', ...this.crankReply() } }
    }

    if (!s.enabled) return this.disabled()

    switch (route) {
      case 'authorize':
        s.authorized = true
        return { status: 200, payload: { status: 'authorized' } }
      case 'clear-emergency':
        this.clearCalls.push({ at: Date.now(), body })
        if (this.clearRefusal)
          return { status: this.clearRefusal.status, payload: { detail: this.clearRefusal.detail } }
        if (this.activeInterlocks.length) {
          return {
            status: 409,
            payload: {
              detail: `Cannot clear: interlock still active (${this.activeInterlocks.join(', ')})`,
            },
          }
        }
        s.emergency_stop_active = false
        s.interlock_reason = null
        return this.ok()
      case 'left-lever':
      case 'right-lever': {
        if (s.emergency_stop_active) return this.reject('emergency stop active')
        s[route === 'left-lever' ? 'left_lever' : 'right_lever'] = body?.value ?? 0
        if (s.reversing && s.blade_engaged) s.blade_engaged = false
        this.derive()
        return this.ok({ left_lever: s.left_lever, right_lever: s.right_lever, moving: s.moving })
      }
      case 'throttle':
        if (s.emergency_stop_active) return this.reject('emergency stop active')
        s.throttle = body?.value ?? 0
        return this.ok({ throttle: s.throttle })
      case 'blade':
        if (body?.engaged) {
          if (this.forcedBladeRefusal) return this.reject(this.forcedBladeRefusal)
          if (s.emergency_stop_active) return this.reject('emergency stop active')
          if (!s.authorized) return this.reject('motors not authorized')
          if (!s.engine_running) return this.reject('engine must be running to engage blade')
          if (s.reversing) return this.reject('cannot engage blade while in reverse')
        }
        s.blade_engaged = !!body?.engaged
        return this.ok({ blade_engaged: s.blade_engaged })
      case 'starter/start': {
        this.starter.start += 1
        if (this.crank) {
          this.crank.lastKeepalive = Date.now()
          return { status: 200, payload: { status: 'ok', ...this.crankReply() } }
        }
        const blocker = this.crankBlocker()
        if (blocker) return this.reject(blocker)
        if (this.crankEndedAt !== null) {
          const left = this.config.restS - (Date.now() - this.crankEndedAt) / 1000
          if (left > 0) return this.reject(`starter resting (${left.toFixed(1)} s left)`)
        }
        this.crank = { startedAt: Date.now(), lastKeepalive: Date.now(), engineBefore: s.engine }
        s.crank_id += 1
        s.cranking = true
        s.crank_end_reason = null
        s.engine = 'starting'
        return this.ok(this.crankReply())
      }
      case 'starter/keepalive': {
        this.starter.keepalive += 1
        if (!this.crank || (body?.crank_id != null && body.crank_id !== s.crank_id)) {
          return {
            status: 200,
            payload: { status: 'rejected', reason: 'not cranking', ...this.crankReply() },
          }
        }
        this.crank.lastKeepalive = Date.now()
        return { status: 200, payload: { status: 'ok', ...this.crankReply() } }
      }
      default:
        return { status: 404, payload: { detail: 'Not Found' } }
    }
  }

  // --- missions --------------------------------------------------------------
  private handleMissions(method: string, pathname: string, body: any): SimResponse | null {
    if (pathname === '/api/v2/missions/list' && method === 'GET')
      return { status: 200, payload: this.missions }
    if (pathname === '/api/v2/planning/jobs' && method === 'GET')
      return { status: 200, payload: this.jobs }
    if (pathname === '/api/v2/planning/jobs' && method === 'POST') {
      const job = {
        id: `job-${this.jobs.length + 1}`,
        name: body?.name ?? '',
        zones: body?.zones ?? [],
        priority: 1,
        enabled: true,
        created_at: new Date().toISOString(),
      }
      this.jobs.push(job)
      return { status: 201, payload: job }
    }
    if (pathname === '/api/v2/navigation/status' && method === 'GET') {
      return {
        status: 200,
        payload: {
          mode: 'idle',
          active: false,
          mission_id: null,
          mission_status: null,
          completion_percentage: 0,
        },
      }
    }
    const m = /^\/api\/v2\/missions\/([^/]+)\/(status|start|pause|resume|abort)$/.exec(pathname)
    if (m) {
      const [, id, action] = m
      const st = this.missionStatuses[id]
      if (!st) return { status: 404, payload: { detail: 'Mission not found.' } }
      if (action === 'status') return { status: 200, payload: st }
      if (action === 'start' || action === 'resume') {
        if (this.state.emergency_stop_active) {
          return {
            status: 404,
            payload: {
              detail: `Emergency stop active - clear it before ${action === 'start' ? 'starting' : 'resuming'} a mission.`,
            },
          }
        }
        if (action === 'resume' && st.status !== 'paused') {
          return { status: 404, payload: { detail: 'Mission is not paused or does not exist.' } }
        }
        st.status =
          action === 'start' && this.missionStartOutcome === 'failed' ? 'failed' : 'running'
        return {
          status: 200,
          payload: { status: action === 'start' ? 'Mission started' : 'Mission resumed' },
        }
      }
      if (action === 'pause') st.status = 'paused'
      if (action === 'abort') st.status = 'aborted'
      return { status: 200, payload: { status: `Mission ${action}` } }
    }
    return null
  }

  /** What the E-stop does to missions: a running one is parked as paused. */
  parkMissionsForEstop() {
    for (const st of Object.values(this.missionStatuses))
      if (st.status === 'running') st.status = 'paused'
  }
}
