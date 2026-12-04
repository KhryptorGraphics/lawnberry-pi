/**
 * A small stand-in for backend/src/services/tractor_service.py and the routes in
 * backend/src/api/routers/{tractor,missions,planning}.py, for the browser tests.
 * It copies the rules the backend enforces (interlocks, authorisation gating
 * motion, press-and-hold starter limits, 503 when disabled, 409 on a clear under
 * an active interlock, 409 {detail, reason} mission refusals) and nothing more.
 *
 * Status codes, bodies, reason strings and interlock details were compared with
 * a real backend in SIM_MODE=1 on 2026-11-22 (tests/e2e-live/live-smoke.spec.ts
 * drives the same flows against it). It is still a mock, and nothing here was
 * checked on the mower.
 */

export interface SimResponse {
  status: number
  payload: unknown
}

const NEUTRAL_EPS = 0.05
const DISABLED_DETAIL = 'Tractor platform is disabled in config/tractor.yaml (enabled: false)'

export interface SimConfig {
  minCrankS: number
  maxCrankS: number
  keepaliveTimeoutS: number
  restS: number
}

/** `reason` values of a mission refusal (backend/src/models/mission.py MissionReason). */
type MissionReason =
  | 'estop'
  | 'operator'
  | 'engine_not_running'
  | 'not_authorized'
  | 'geofence'
  | 'resume_refused'
  | 'invalid_state'
  | 'error'

export class TractorSim {
  state: Record<string, any> = TractorSim.initial()

  /**
   * Send the backend state additions (plan/2026-11-22-alignment/06-backend-state-additions.md:
   * interlocks, tilt, engine_state, starter limits). The real backend always sends them, so
   * this is on. A spec that tests the client-derived fallback switches it off.
   */
  additions = true

  config: SimConfig = { minCrankS: 0.5, maxCrankS: 5, keepaliveTimeoutS: 0.6, restS: 10 }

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

  /** What an accepted mission start does after its 200: run (default), or fail inside its task. */
  missionStartOutcome: 'running' | 'failed' = 'running'

  /** When set, start/resume answer 409 `geofence` with this detail (no boundary saved, a leg leaves it ...). */
  geofenceRefusal: string | null = null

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

  private restRemainingS(): number {
    if (this.crankEndedAt === null) return 0
    return Math.max(0, this.config.restS - (Date.now() - this.crankEndedAt) / 1000)
  }

  private engineMark() {
    const e = this.state.engine
    return e === 'running' ? 'assumed_running' : e === 'starting' ? 'cranking' : 'off'
  }

  /**
   * The fields of 06-backend-state-additions.md section 1, from this sim's own state.
   * Labels, `blocks` and `detail` strings are the real backend's (SIM, 2026-11-22):
   * an unmet item's detail is the string the refused command returns in `reason`.
   */
  private additionFields() {
    const s = this.state
    const item = (id: string, label: string, ok: boolean, blocks: string[], met: string, unmet: string) => ({
      id,
      label,
      state: ok ? 'met' : 'unmet',
      met: ok,
      blocks,
      detail: ok ? met : unmet,
    })
    const neutral = Math.abs(s.left_lever) <= NEUTRAL_EPS && Math.abs(s.right_lever) <= NEUTRAL_EPS
    const rest = this.restRemainingS()
    const motion = ['levers', 'throttle', 'blade_on', 'starter']
    const tiltDetail = 'tilt sensor not reading \u2014 tilt protection inactive'
    return {
      engine_state: this.engineMark(),
      engine_run_sensor: false,
      engine_kill_output: false,
      min_crank_s: this.config.minCrankS,
      max_crank_s: this.config.maxCrankS,
      keepalive_timeout_s: this.config.keepaliveTimeoutS,
      rest_s: this.config.restS,
      rest_remaining_s: Math.round(rest * 1000) / 1000,
      tilt: {
        source: 'unavailable',
        roll_deg: null,
        pitch_deg: null,
        limit_deg: 30,
        age_s: null,
        tilt_protection_active: false,
        detail: tiltDetail,
      },
      tilt_protection_active: false,
      interlocks: [
        item('platform_enabled', 'Platform enabled', s.enabled !== false, [...motion, 'authorize', 'clear_emergency'], 'enabled in config/tractor.yaml', DISABLED_DETAIL),
        item('estop_clear', 'E-stop clear', !s.emergency_stop_active, motion, 'no emergency stop is latched', 'emergency stop active'),
        item('authorized', 'Authorised', !!s.authorized, motion, 'authorised: levers, throttle, blade-on and the starter are allowed', 'motors not authorized'),
        item('blade_off', 'Blade off', !s.blade_engaged, ['starter'], 'blade/PTO is off', 'blade/PTO must be disengaged to start'),
        item('levers_neutral', 'Levers neutral', neutral, ['starter'], 'both drive levers are neutral', 'drive levers must be neutral to start'),
        item('crank_rest', 'Starter rested', rest <= 0, ['starter'], 'the starter may be cranked', `starter resting (${rest.toFixed(1)} s left)`),
        item('engine_running', 'Engine marked running', s.engine === 'running', ['blade_on'], 'marked running (assumed: there is no engine-run sensor)', 'engine must be running to engage blade'),
        item('not_reversing', 'Not reversing', !s.reversing, ['blade_on'], 'not in reverse', 'cannot engage blade while in reverse'),
        // An active tilt interlock holds the clear. Otherwise there is no fresh tilt
        // reading: the protection gates nothing, and says so.
        this.activeInterlocks.includes('tilt_detected')
          ? { id: 'tilt', label: 'Tilt within limit', state: 'unmet', met: false, blocks: ['clear_emergency'], detail: 'tilt limit exceeded: the E-stop is latched and cannot be cleared' }
          : { id: 'tilt', label: 'Tilt within limit', state: 'inactive', met: false, blocks: [], detail: tiltDetail },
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
      engine_state: this.engineMark(),
      engine_run_sensor: false,
      min_crank_s: this.config.minCrankS,
      max_crank_s: this.config.maxCrankS,
      keepalive_timeout_s: this.config.keepaliveTimeoutS,
      rest_s: this.config.restS,
      rest_remaining_s: Math.round(this.restRemainingS() * 1000) / 1000,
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
    // A release sooner than min_crank_s is a tap: it does not mark the engine running.
    if (reason === 'released' && elapsed < this.config.minCrankS) reason = 'too_short'
    this.crankEndedAt = Date.now()
    this.state.cranking = false
    this.state.crank_end_reason = reason
    this.state.last_crank_s = Math.round(elapsed * 1000) / 1000
    // No engine-run sensor: a release is taken as a start, stop-engine marks it off,
    // anything else restores the state from before the crank.
    this.state.engine =
      reason === 'released' ? 'running' : reason === 'stop_engine' ? 'off' : this.crank.engineBefore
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
      // Revoking also writes both levers to neutral, and pauses a mission that was driving.
      this.endCrank('revoked')
      Object.assign(s, { authorized: false, left_lever: 0, right_lever: 0 })
      this.pauseRunningMissions('not_authorized', "Paused: the tractor's authorisation was revoked. Authorise it, then resume.")
      this.touch()
      this.derive()
      return { status: 200, payload: { status: 'revoked' } }
    }
    if (route === 'stop-engine') {
      this.endCrank('stop_engine')
      s.blade_engaged = false
      s.engine = 'off'
      return this.ok({
        engine: 'off',
        engine_state: 'off',
        engine_kill_output: false,
        detail:
          'No engine-kill output is fitted: only the software engine mark was set to off. Stop the engine at the mower.',
      })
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
        // Authorisation gates motion: off neutral is refused, neutral never is.
        if (!s.authorized && Math.abs(body?.value ?? 0) > NEUTRAL_EPS) return this.reject('motors not authorized')
        s[route === 'left-lever' ? 'left_lever' : 'right_lever'] = body?.value ?? 0
        if (s.reversing && s.blade_engaged) s.blade_engaged = false
        this.derive()
        return this.ok({ left_lever: s.left_lever, right_lever: s.right_lever, moving: s.moving })
      }
      case 'throttle':
        if (s.emergency_stop_active) return this.reject('emergency stop active')
        if (!s.authorized && (body?.value ?? 0) > 0) return this.reject('motors not authorized')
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
        const left = this.restRemainingS()
        if (left > 0) return this.reject(`starter resting (${left.toFixed(1)} s left)`)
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
    if (pathname === '/api/v2/missions/create' && method === 'POST') {
      if (!Array.isArray(body?.waypoints)) {
        return { status: 422, payload: { detail: [{ type: 'missing', loc: ['body', 'waypoints'], msg: 'Field required', input: body ?? null }] } }
      }
      const mission = {
        id: `mission-${this.missions.length + 1}`,
        name: body?.name ?? '',
        waypoints: body.waypoints,
        created_at: new Date().toISOString(),
      }
      this.missions.push(mission)
      this.missionStatuses[mission.id] = { mission_id: mission.id, status: 'idle', current_waypoint_index: null, completion_percentage: 0 }
      return { status: 200, payload: mission }
    }
    // Quick Mow. HTTP 200 whatever happens: a refusal is status 'rejected' with detail and reason.
    if (pathname === '/api/v2/navigation/start' && method === 'POST') {
      const blocked = this.autonomyBlocker('start')
      return {
        status: 200,
        payload: blocked
          ? { status: 'rejected', mode: 'idle', mission_id: null, detail: blocked.detail, reason: blocked.reason }
          : { status: 'started', mode: 'autonomous', mission_id: 'mission-quick-mow', waypoint_count: 12 },
      }
    }
    const jobId = /^\/api\/v2\/planning\/jobs\/([^/]+)$/.exec(pathname)
    if (jobId && method === 'DELETE') {
      const index = this.jobs.findIndex((j) => j.id === jobId[1])
      if (index < 0) return { status: 404, payload: { detail: 'Planning job not found' } }
      this.jobs.splice(index, 1)
      return { status: 204, payload: null }
    }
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
    const job = /^\/api\/v2\/planning\/jobs\/([^/]+)\/(start|pause|resume|cancel)$/.exec(pathname)
    if (job && method === 'POST') return this.handleJobAction(job[1], job[2])

    const m = /^\/api\/v2\/missions\/([^/]+)\/(status|start|pause|resume|abort)$/.exec(pathname)
    if (m) {
      const [, id, action] = m
      const st = this.missionStatuses[id]
      // 404 is an unknown mission and nothing else; every refusal is a 409 {detail, reason}.
      if (!st) return { status: 404, payload: { detail: 'Mission not found.' } }
      const refuse = (detail: string, reason: MissionReason): SimResponse => ({ status: 409, payload: { detail, reason } })
      if (action === 'status') {
        return { status: 200, payload: { pause_reason: null, failure_reason: null, reason_detail: null, ...st } }
      }
      if (action === 'start' || action === 'resume') {
        if (action === 'start' && st.status === 'running') return refuse('Mission is already running.', 'invalid_state')
        if (action === 'resume' && st.status !== 'paused') {
          return refuse(`Mission is not paused (it is ${st.status}).`, 'invalid_state')
        }
        const blocked = this.autonomyBlocker(action)
        if (blocked) {
          if (action === 'resume') Object.assign(st, { pause_reason: 'resume_refused', reason_detail: blocked.detail })
          return refuse(blocked.detail, blocked.reason)
        }
        if (action === 'start' && this.missionStartOutcome === 'failed') {
          // Accepted, then fails inside its task: the status says why.
          Object.assign(st, { status: 'failed', pause_reason: null, failure_reason: 'error', reason_detail: 'Mission failed: simulated error.' })
        } else {
          Object.assign(st, { status: 'running', pause_reason: null, failure_reason: null, reason_detail: null })
        }
        return {
          status: 200,
          payload: { status: action === 'start' ? 'Mission started' : 'Mission resumed' },
        }
      }
      if (action === 'pause') {
        if (st.status !== 'running') return refuse(`Mission is not running (it is ${st.status}).`, 'invalid_state')
        Object.assign(st, { status: 'paused', pause_reason: 'operator', reason_detail: 'Paused by the operator.' })
        return { status: 200, payload: { status: 'Mission paused' } }
      }
      Object.assign(st, { status: 'aborted', pause_reason: null, reason_detail: 'Aborted by the operator.' })
      return { status: 200, payload: { status: 'Mission aborted' } }
    }
    return null
  }

  /** Why autonomy may not start or resume now, in the backend's own words and order. */
  private autonomyBlocker(action: 'start' | 'resume'): { detail: string; reason: MissionReason } | null {
    const s = this.state
    const verb = action === 'start' ? 'start' : 'resume'
    if (s.emergency_stop_active) {
      return { detail: `Emergency stop active - clear it before ${verb === 'start' ? 'starting' : 'resuming'} a mission.`, reason: 'estop' }
    }
    if (s.enabled && !s.authorized) {
      return { detail: `Cannot ${verb}: the tractor is not authorised (authorise it on the Tractor page first).`, reason: 'not_authorized' }
    }
    if (s.enabled && s.engine !== 'running') {
      return { detail: `Cannot ${verb}: the engine is not running (crank it with the press-and-hold starter first).`, reason: 'engine_not_running' }
    }
    if (this.geofenceRefusal) return { detail: this.geofenceRefusal, reason: 'geofence' }
    return null
  }

  /** POST /planning/jobs/{id}/{action}: always HTTP 200; `job.last_action.accepted` and `autonomy.status` say what happened. */
  private handleJobAction(id: string, action: string): SimResponse {
    const job = this.jobs.find((j) => j.id === id)
    if (!job) return { status: 404, payload: { detail: 'Planning job not found' } }
    const blocked = action === 'start' || action === 'resume' ? this.autonomyBlocker(action) : null
    const done: Record<string, string> = { start: 'running', pause: 'paused', resume: 'running', cancel: 'cancelled' }
    const result = blocked ? 'rejected' : action === 'start' ? 'started' : action === 'cancel' ? 'stopped' : done[action]
    if (!blocked) {
      job.status = done[action]
      job.mission_id = job.mission_id ?? `mission-${id}`
    }
    job.status = job.status ?? 'idle'
    job.mission_id = job.mission_id ?? null
    job.last_action = {
      action,
      accepted: !blocked,
      result,
      reason: blocked?.reason ?? null,
      detail: blocked?.detail ?? null,
      at: new Date().toISOString(),
    }
    const autonomy = blocked
      ? { status: 'rejected', mode: 'idle', mission_id: null, detail: blocked.detail, reason: blocked.reason }
      : { status: result, mode: action === 'cancel' ? 'idle' : action === 'pause' ? 'paused' : 'autonomous', mission_id: job.mission_id }
    return { status: 200, payload: { job, autonomy } }
  }

  private pauseRunningMissions(reason: MissionReason, detail: string) {
    for (const st of Object.values(this.missionStatuses)) {
      if (st.status === 'running') Object.assign(st, { status: 'paused', pause_reason: reason, reason_detail: detail })
    }
  }

  /** What the E-stop does to missions: a running one is parked as paused. */
  parkMissionsForEstop() {
    this.pauseRunningMissions('estop', 'Emergency stop (tractor_api).')
  }
}
