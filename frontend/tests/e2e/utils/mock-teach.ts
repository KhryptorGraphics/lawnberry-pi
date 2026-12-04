// Teach-and-repeat by the rules of backend/src/services/teach_service.py,
// backend/src/services/teach_geometry.py and backend/src/api/routers/teach.py
// (plan/2026-11-22-alignment/08-teach-and-repeat.md). A spec FEEDS position samples
// (feed()); the mock applies the recorder's quality bar and down-sampling to each, exactly as
// the backend's sampling loop does. It answers recorder routes only: nothing here moves a mower.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

export interface DriveSample {
  lat: number | null
  lon: number | null
  /** The receiver's RTK state. */
  rtk: 'fixed' | 'float' | 'none'
  accuracy_m: number | null
  stale?: boolean
}

type LL = [number, number]
type XY = [number, number]
type Kind = 'boundary' | 'exclusion' | 'path'
type Quality = 'fixed' | 'float'
const REASONS = [
  'no_position',
  'stale',
  'no_fix',
  'rtk_float',
  'accuracy',
  'accuracy_unknown',
] as const
type Reason = (typeof REASONS)[number]

// --- defaults: TeachSettings / teach_geometry ------------------------------------------------
export const TEACH_DEFAULTS = {
  min_spacing_m: 0.25,
  max_accuracy_m: 0.05,
  float_max_accuracy_m: 0.2,
  max_closing_gap_m: 5.0,
  /** With close=false the ends must already meet this closely. */
  closed_gap_m: 0.5,
  min_area_m2: 4.0,
  outlier_untimed_jump_m: 10.0,
}

/** The age the mock gives a stale sample (the backend's limit is 2.0 s). */
const STALE_AGE_S = 7.5
const M_PER_DEG = 111_320
const toXY = (p: LL, o: LL): XY => [
  (p[1] - o[1]) * M_PER_DEG * Math.cos((o[0] * Math.PI) / 180),
  (p[0] - o[0]) * M_PER_DEG,
]
const dist = (a: XY, b: XY) => Math.hypot(a[0] - b[0], a[1] - b[1])
const metres = (a: LL, b: LL) => dist(toXY(a, a), toXY(b, a))

/** Douglas-Peucker on an open line, tolerance in metres; 0 returns the input. */
function simplify(points: XY[], tol: number): number[] {
  if (tol <= 0 || points.length < 3) return points.map((_, i) => i)
  const keep = new Set<number>([0, points.length - 1])
  const stack: Array<[number, number]> = [[0, points.length - 1]]
  while (stack.length) {
    const [a, b] = stack.pop()!
    let worst = -1
    let far = 0
    const [ax, ay] = points[a]
    const [bx, by] = points[b]
    const len = Math.hypot(bx - ax, by - ay)
    for (let i = a + 1; i < b; i++) {
      const [px, py] = points[i]
      const d =
        len === 0
          ? Math.hypot(px - ax, py - ay)
          : Math.abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / len
      if (d > far) {
        far = d
        worst = i
      }
    }
    if (worst >= 0 && far > tol) {
      keep.add(worst)
      stack.push([a, worst], [worst, b])
    }
  }
  return [...keep].sort((x, y) => x - y)
}

const cross = (o: XY, a: XY, b: XY) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
/** Proper crossing of segments p1p2 and p3p4 (shared endpoints do not count); the crossing point or null. */
function crossing(p1: XY, p2: XY, p3: XY, p4: XY): XY | null {
  const d1 = cross(p3, p4, p1)
  const d2 = cross(p3, p4, p2)
  const d3 = cross(p1, p2, p3)
  const d4 = cross(p1, p2, p4)
  if (d1 * d2 < 0 && d3 * d4 < 0) {
    const t = d1 / (d1 - d2)
    return [p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])]
  }
  return null
}
function selfIntersection(ring: XY[]): XY | null {
  const n = ring.length
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue // neighbours through the closing edge
      const hit = crossing(ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n])
      if (hit) return hit
    }
  }
  return null
}
const area = (ring: XY[]) =>
  Math.abs(ring.reduce((sum, p, i) => sum + cross([0, 0], p, ring[(i + 1) % ring.length]), 0)) / 2
function inside(p: XY, ring: XY[]): boolean {
  let hit = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i]
    const [xj, yj] = ring[j]
    if (yi > p[1] !== yj > p[1] && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) hit = !hit
  }
  return hit
}

interface Recording {
  id: string
  kind: Kind
  name: string
  state: 'recording' | 'paused' | 'stopped' | 'saved'
  started_at: string
  stopped_at: string | null
  updated_at: string
  track: Array<[number, number, Quality]>
  distance_m: number
  skipped_close: number
  rejected: Record<Reason, number>
  last_rejection: { reason: string; detail: string; at: string } | null
  settings: {
    allow_float: boolean
    min_spacing_m: number
    max_accuracy_m: number
    float_max_accuracy_m: number
  }
  resumed_after_restart: boolean
  saved: { type: 'zone' | 'job'; id: string; name: string } | null
}

export class MockTeach implements MockFeature {
  recordings: Recording[] = []
  /** The recording the status shows: recording, paused or stopped and not yet saved. */
  activeId: string | null = null
  /** The last sample fed: the "live fix" the status reports, also while idle. */
  lastSample: DriveSample | null = { lat: 37.7749, lon: -122.4194, rtk: 'fixed', accuracy_m: 0.014 }
  simulated = true
  /** When set, GET /teach/status answers this status instead (a failing backend). */
  statusFailure: number | null = null
  /** Planning jobs saved from paths, as the save route created them. */
  savedJobs: any[] = []
  private seq = 0

  /**
   * `map` is the map envelope the maps routes hold ({zones: [...]}); a saved boundary or
   * exclusion is written into it in the same `zones` format.
   */
  private readonly map: () => any
  constructor(map: () => any) {
    this.map = map
  }

  private get active(): Recording | null {
    return this.recordings.find((r) => r.id === this.activeId) ?? null
  }

  /** teach_quality.judge(): the reason a sample is not recorded and its cause in words, or its quality. */
  private judge(
    s: DriveSample | null,
    settings: Recording['settings']
  ): { reason?: Reason; cause: string; quality?: Quality } {
    if (!s || s.lat === null || s.lon === null)
      return { reason: 'no_position', cause: 'No GPS position' }
    if (s.stale)
      return {
        reason: 'stale',
        cause: `The GPS position is stale (${STALE_AGE_S.toFixed(1)} s old)`,
      }
    if (s.rtk === 'none')
      return { reason: 'no_fix', cause: 'No RTK fix (the receiver reports NO_RTK)' }
    if (s.rtk === 'float' && !settings.allow_float)
      return { reason: 'rtk_float', cause: 'RTK float' }
    if (s.accuracy_m === null || s.accuracy_m < 0)
      return { reason: 'accuracy_unknown', cause: 'The GPS did not report its accuracy' }
    const float = s.rtk === 'float'
    const limit = float ? settings.float_max_accuracy_m : settings.max_accuracy_m
    const kind = float ? 'RTK float' : 'RTK fixed'
    if (s.accuracy_m > limit)
      return {
        reason: 'accuracy',
        cause: `${kind}, but the accuracy (${s.accuracy_m.toFixed(2)} m) is worse than the ${limit} m limit`,
      }
    return {
      quality: float ? 'float' : 'fixed',
      cause: `${kind}, accuracy ${s.accuracy_m.toFixed(2)} m`,
    }
  }

  /** One pass of the sampling loop per sample. Samples fed while not recording only update the live fix. */
  feed(samples: DriveSample[]) {
    for (const s of samples) {
      this.lastSample = s
      const rec = this.active
      if (!rec || rec.state !== 'recording') continue
      const verdict = this.judge(s, rec.settings)
      const now = new Date().toISOString()
      rec.updated_at = now
      if (verdict.reason) {
        rec.rejected[verdict.reason]++
        rec.last_rejection = { reason: verdict.reason, detail: verdict.cause, at: now }
        continue
      }
      const here: LL = [s.lat as number, s.lon as number]
      const last = rec.track[rec.track.length - 1]
      if (last) {
        const d = metres([last[0], last[1]], here)
        if (d < rec.settings.min_spacing_m) {
          rec.skipped_close++
          continue
        }
        rec.distance_m += d
      }
      rec.track.push([here[0], here[1], verdict.quality as Quality])
    }
  }

  /** A backend restart: a recording in progress comes back PAUSED, with every stored point. */
  restart() {
    const rec = this.active
    if (rec && (rec.state === 'recording' || rec.state === 'paused')) {
      rec.state = 'paused'
      rec.resumed_after_restart = true
    }
  }

  private status(since = 0) {
    const rec = this.active
    const settings = rec?.settings ?? {
      allow_float: false,
      min_spacing_m: TEACH_DEFAULTS.min_spacing_m,
      max_accuracy_m: TEACH_DEFAULTS.max_accuracy_m,
      float_max_accuracy_m: TEACH_DEFAULTS.float_max_accuracy_m,
    }
    const s = this.lastSample
    const verdict = this.judge(s, settings)
    const quality =
      verdict.quality === 'fixed'
        ? 'ok'
        : verdict.quality === 'float'
          ? 'float'
          : verdict.reason === 'no_position'
            ? 'none'
            : 'rejected'
    const recording = rec?.state === 'recording'
    const detail = !verdict.reason
      ? verdict.cause + (quality === 'float' ? ': points are recorded and flagged as float.' : '.')
      : recording
        ? `${verdict.cause}: points are not being recorded.`
        : `${verdict.cause}: a recording would not store points now.`
    const from = Math.max(0, Math.min(since, rec?.track.length ?? 0))
    const floats = rec?.track.filter((p) => p[2] === 'float').length ?? 0
    const total = rec ? REASONS.reduce((n, r) => n + rec.rejected[r], 0) : 0
    return {
      state: rec ? (rec.state === 'saved' ? 'idle' : rec.state) : 'idle',
      recording_id: rec?.id ?? null,
      kind: rec?.kind ?? null,
      name: rec?.name ?? null,
      started_at: rec?.started_at ?? null,
      updated_at: rec?.updated_at ?? null,
      points: rec?.track.length ?? 0,
      float_points: floats,
      distance_m: Number((rec?.distance_m ?? 0).toFixed(3)),
      skipped_close: rec?.skipped_close ?? 0,
      rejected: {
        total,
        reasons: rec ? { ...rec.rejected } : Object.fromEntries(REASONS.map((r) => [r, 0])),
      },
      last_rejection: rec?.last_rejection ?? null,
      fix: {
        rtk_status: s
          ? s.rtk === 'fixed'
            ? 'RTK_FIXED'
            : s.rtk === 'float'
              ? 'RTK_FLOAT'
              : 'NO_RTK'
          : null,
        fix_state:
          !s || s.lat === null
            ? 'unavailable'
            : s.stale
              ? 'stale'
              : this.simulated
                ? 'simulated'
                : 'fresh',
        accuracy_m: s?.accuracy_m ?? null,
        age_s: s ? (s.stale ? STALE_AGE_S : 0.2) : null,
        stale: !!s?.stale,
        quality,
        detail,
      },
      warning: rec?.resumed_after_restart
        ? 'The backend restarted during this recording. It is paused: resume to continue the same track, or stop.'
        : recording && verdict.reason
          ? `${verdict.cause}: points are not being recorded. Wait for ${verdict.reason === 'rtk_float' || verdict.reason === 'no_fix' ? 'RTK fixed' : 'a better fix'} or stop.`
          : rec && floats
            ? `${floats} point(s) were recorded with RTK float. They are less accurate than RTK fixed.`
            : null,
      settings,
      resumed_after_restart: rec?.resumed_after_restart ?? false,
      simulated: this.simulated,
      track_from: from,
      track: rec ? rec.track.slice(from) : [],
    }
  }

  private row(r: Recording) {
    return {
      id: r.id,
      kind: r.kind,
      name: r.name,
      state: r.state,
      points: r.track.length,
      float_points: r.track.filter((p) => p[2] === 'float').length,
      distance_m: Number(r.distance_m.toFixed(3)),
      started_at: r.started_at,
      stopped_at: r.stopped_at,
      saved: r.saved,
    }
  }

  private zoneRing(type: string): LL[][] {
    return (this.map()?.zones ?? [])
      .filter((z: any) => z.zone_type === type)
      .map((z: any) =>
        (z.geometry?.coordinates?.[0] ?? [])
          .slice(0, -1)
          .map(([lng, lat]: number[]) => [lat, lng] as LL)
      )
      .filter((ring: LL[]) => ring.length > 2)
  }

  /**
   * teach_review.review_recording, in its order: still_recording, too few points, outliers
   * (the untimed rule: the samples here carry no time), Douglas-Peucker, float warning, the gap
   * (5 m when closing is allowed, 0.5 m when it is not), area, self-intersection, minimum area,
   * then containment against the saved map.
   */
  review(r: Recording, tolerance: number, close: boolean) {
    const ring = r.kind !== 'path'
    const need = ring ? 3 : 2
    const problems: Array<{ code: string; message: string; where: LL | null; blocking: boolean }> =
      []
    const problem = (code: string, message: string, where: LL | null = null, blocking = true) =>
      problems.push({ code, message, where, blocking })
    if (r.state === 'recording' || r.state === 'paused')
      problem(
        'still_recording',
        'This recording is not stopped yet. This is a preview; stop it to save.'
      )
    const raw = r.track.map((p) => [p[0], p[1]] as LL)
    const result = {
      recording_id: r.id,
      kind: r.kind,
      simplify_tolerance_m: tolerance,
      raw_points: raw.length,
      outliers_removed: 0,
      points: raw.length,
      float_points: r.track.filter((p) => p[2] === 'float').length,
      geometry: raw,
      closing_gap_m: null as number | null,
      closing_segment: null as [LL, LL] | null,
      area_m2: null as number | null,
      perimeter_m: null as number | null,
      length_m: null as number | null,
      problems,
      can_save: false,
    }
    const tooFew = (count: number) => {
      problem(
        'too_few_points',
        `Only ${count} usable point(s) were recorded; a ${r.kind} needs at least ${need}.`
      )
      return result
    }
    if (raw.length < need) return tooFew(raw.length)

    const origin: LL = raw[0]
    const xy = raw.map((p) => toXY(p, origin))
    const back = (p: XY): LL => [
      origin[0] + p[1] / M_PER_DEG,
      origin[1] + p[0] / (M_PER_DEG * Math.cos((origin[0] * Math.PI) / 180)),
    ]
    // Untimed outlier: both jumps and the distance from the line between its neighbours exceed 10 m.
    const keptIdx = xy
      .map((_, i) => i)
      .filter((i) => {
        if (i === 0 || i === xy.length - 1) return true
        const [a, p, b] = [xy[i - 1], xy[i], xy[i + 1]]
        const len = dist(a, b)
        const off = len === 0 ? dist(p, a) : Math.abs(cross(a, b, p)) / len
        return !(
          Math.min(dist(a, p), dist(p, b)) > TEACH_DEFAULTS.outlier_untimed_jump_m &&
          off > TEACH_DEFAULTS.outlier_untimed_jump_m
        )
      })
    result.outliers_removed = raw.length - keptIdx.length
    result.float_points = keptIdx.filter((i) => r.track[i][2] === 'float').length
    const clean = keptIdx.map((i) => xy[i])
    const simple = simplify(clean, tolerance).map((i) => clean[i])
    const points = simple.map(back)
    result.points = points.length
    result.geometry = points
    if (points.length < need) return tooFew(points.length)

    if (result.float_points)
      problem(
        'float_points',
        `${result.float_points} point(s) were recorded with RTK float and are less accurate than RTK fixed.`,
        null,
        false
      )

    const open = simple.slice(1).reduce((sum, p, i) => sum + dist(simple[i], p), 0)
    if (!ring) {
      result.length_m = Number(open.toFixed(3))
    } else {
      const gap = dist(simple[simple.length - 1], simple[0])
      result.closing_gap_m = Number(gap.toFixed(3))
      const limit = close ? TEACH_DEFAULTS.max_closing_gap_m : TEACH_DEFAULTS.closed_gap_m
      if (gap > limit) {
        problem(
          'gap_too_large',
          `The track ends ${gap.toFixed(2)} m from where it started (limit ${limit} m). ` +
            (close
              ? 'Drive back to where the recording started.'
              : 'Allow closing, or drive back to where the recording started.'),
          points[points.length - 1]
        )
      } else if (close) {
        result.closing_segment = [points[points.length - 1], points[0]]
      }
      const a = area(simple)
      result.area_m2 = Number(a.toFixed(3))
      result.perimeter_m = Number((open + gap).toFixed(3))
      const hit = selfIntersection(simple)
      if (hit)
        problem(
          'self_intersection',
          `The ${r.kind} crosses itself. Record it again without crossing the track.`,
          back(hit)
        )
      if (a < TEACH_DEFAULTS.min_area_m2)
        problem(
          'area_too_small',
          `The enclosed area is ${a.toFixed(2)} m2; the minimum is ${TEACH_DEFAULTS.min_area_m2} m2.`
        )
    }

    // Containment (teach_review._containment_problems), against the map as saved.
    const local = (zone: LL[]) => zone.map((p) => toXY(p, origin))
    const boundaries = this.zoneRing('boundary').map(local)
    const exclusions = this.zoneRing('exclusion').map(local)
    const edges = (pts: XY[], closed: boolean) =>
      pts
        .slice(0, closed ? pts.length : pts.length - 1)
        .map((p, i) => [p, pts[(i + 1) % pts.length]] as [XY, XY])
    const crosses = (zone: XY[]) => {
      for (const [p, q] of edges(simple, ring))
        for (const [c, d] of edges(zone, true)) {
          const hit = crossing(p, q, c, d)
          if (hit) return hit
        }
      return null
    }
    /** Where the geometry is outside `zone`, or null when it is wholly inside. */
    const leaves = (zone: XY[]) => simple.find((p) => !inside(p, zone)) ?? crosses(zone)
    /** Where the geometry is inside or across `zone`, or null when it stays clear of it. */
    const touches = (zone: XY[]) =>
      simple.find((p) => inside(p, zone)) ??
      crosses(zone) ??
      (ring ? zone.find((p) => inside(p, simple)) : undefined) ??
      null
    const what = r.kind === 'exclusion' ? 'exclusion zone' : 'path'
    if (r.kind === 'boundary') {
      const hit = boundaries.map(touches).find((w) => w)
      if (hit)
        problem(
          'overlaps_zone',
          'The new boundary overlaps a boundary that is already on the map. Remove or change that boundary in the map editor first.',
          back(hit)
        )
    } else if (!boundaries.length) {
      problem(
        'no_boundary',
        `There is no mowing boundary on the map, so the ${what} cannot be checked. Save a boundary first.`
      )
    } else {
      const outside = boundaries.map(leaves)
      if (outside.every((w) => w))
        problem(
          'outside_boundary',
          `The ${what} is not completely inside the mowing boundary.`,
          back(outside[0] as XY)
        )
      for (const zone of exclusions) {
        const hit = touches(zone)
        if (!hit) continue
        if (r.kind === 'path')
          problem('inside_exclusion', 'The path enters an exclusion zone.', back(hit))
        else
          problem(
            'overlaps_zone',
            'The new exclusion zone overlaps an exclusion zone that is already on the map.',
            back(hit)
          )
        break
      }
    }
    result.can_save = !problems.some((p) => p.blocking)
    return result
  }

  handle(
    method: HttpMethod,
    pathname: string,
    body: any,
    query: URLSearchParams
  ): MockAnswer | null {
    if (!pathname.startsWith('/api/v2/teach')) return null
    const route = pathname.slice('/api/v2/teach'.length)
    const refuse = (status: number, detail: unknown): MockAnswer => ({
      status,
      payload: { detail },
    })
    const rec = this.active

    if (method === 'GET' && route === '/status') {
      if (this.statusFailure) return refuse(this.statusFailure, 'The recorder could not be read.')
      return { status: 200, payload: this.status(Number(query.get('since') ?? 0) || 0) }
    }
    if (method === 'POST' && route === '/start') {
      if (rec && rec.state !== 'saved')
        return refuse(
          409,
          `A recording is already active ("${rec.name}", ${rec.state}). Save or discard it first.`
        )
      const name = typeof body?.name === 'string' ? body.name.trim() : ''
      if (!['boundary', 'exclusion', 'path'].includes(body?.kind))
        return refuse(422, 'kind must be boundary, exclusion or path.')
      if (!name || name.length > 80) return refuse(422, 'name must be 1 to 80 characters.')
      const inRange = (v: unknown, lo: number, hi: number) =>
        v === undefined || (typeof v === 'number' && v >= lo && v <= hi)
      if (!inRange(body.min_spacing_m, 0.05, 5))
        return refuse(422, 'min_spacing_m must be between 0.05 and 5.')
      if (!inRange(body.max_accuracy_m, 0.01, 1))
        return refuse(422, 'max_accuracy_m must be between 0.01 and 1.')
      const now = new Date().toISOString()
      const created: Recording = {
        id: `rec-${++this.seq}`,
        kind: body.kind,
        name,
        state: 'recording',
        started_at: now,
        stopped_at: null,
        updated_at: now,
        track: [],
        distance_m: 0,
        skipped_close: 0,
        rejected: Object.fromEntries(REASONS.map((r) => [r, 0])) as Record<Reason, number>,
        last_rejection: null,
        settings: {
          allow_float: body.allow_float === true,
          min_spacing_m:
            typeof body.min_spacing_m === 'number'
              ? body.min_spacing_m
              : TEACH_DEFAULTS.min_spacing_m,
          max_accuracy_m:
            typeof body.max_accuracy_m === 'number'
              ? body.max_accuracy_m
              : TEACH_DEFAULTS.max_accuracy_m,
          float_max_accuracy_m: TEACH_DEFAULTS.float_max_accuracy_m,
        },
        resumed_after_restart: false,
        saved: null,
      }
      this.recordings.unshift(created)
      this.activeId = created.id
      return { status: 200, payload: this.status() }
    }
    if (method === 'POST' && ['/pause', '/resume', '/stop', '/discard'].includes(route)) {
      const action = route.slice(1)
      if (!rec || rec.state === 'saved')
        return refuse(409, `Cannot ${action}: no recording is active.`)
      if (action === 'pause') {
        if (rec.state !== 'recording')
          return refuse(409, `Cannot pause: the recording is ${rec.state}.`)
        rec.state = 'paused'
      } else if (action === 'resume') {
        if (rec.state !== 'paused')
          return refuse(409, `Cannot resume: the recording is ${rec.state}.`)
        rec.state = 'recording'
        rec.resumed_after_restart = false
      } else if (action === 'stop') {
        if (rec.state === 'stopped')
          return refuse(409, 'Cannot stop: the recording is already stopped.')
        rec.state = 'stopped'
        rec.stopped_at = new Date().toISOString()
      } else {
        this.recordings = this.recordings.filter((r) => r.id !== rec.id)
        this.activeId = null
      }
      return { status: 200, payload: this.status() }
    }
    if (method === 'GET' && route === '/recordings') {
      return { status: 200, payload: { recordings: this.recordings.map((r) => this.row(r)) } }
    }
    const one = /^\/recordings\/([^/]+)(\/review|\/save)?$/.exec(route)
    if (!one) return null
    const target = this.recordings.find((r) => r.id === decodeURIComponent(one[1]))
    if (!target) return refuse(404, 'Recording not found.')
    if (method === 'GET' && !one[2])
      return { status: 200, payload: { ...this.row(target), track: target.track } }
    if (method === 'DELETE' && !one[2]) {
      if (target.state === 'recording' || target.state === 'paused')
        return refuse(409, 'This recording is in progress: use discard.')
      this.recordings = this.recordings.filter((r) => r.id !== target.id)
      if (this.activeId === target.id) this.activeId = null
      return { status: 200, payload: { deleted: target.id } }
    }
    if (method !== 'POST') return null
    const tolerance =
      typeof body?.simplify_tolerance_m === 'number' ? body.simplify_tolerance_m : 0.1
    if (tolerance < 0 || tolerance > 2)
      return refuse(422, 'simplify_tolerance_m must be between 0 and 2.')
    const close = body?.close !== false
    const review = this.review(target, tolerance, close)
    if (one[2] === '/review') return { status: 200, payload: review }

    if (target.state === 'saved') return refuse(409, 'This recording is already saved.')
    if (target.state !== 'stopped') return refuse(409, 'Stop the recording before saving it.')
    if (!review.can_save) {
      const first = review.problems.find((p) => p.blocking)
      return refuse(422, {
        message: first?.message ?? 'The recording has problems.',
        problems: review.problems,
      })
    }
    const name = typeof body?.name === 'string' && body.name.trim() ? body.name.trim() : target.name
    if (target.kind === 'path') {
      // save_path_as_job: a planning job that carries the waypoints. Nothing is started.
      const job = {
        id: `teach-${target.id}`, // stable: a repeated save cannot make a second job
        name,
        kind: 'taught_path',
        zones: [`teach-path:${target.id}`], // matches no zone, so the planning start rejects it
        priority: 1,
        waypoints: review.geometry.map(([lat, lon]) => ({ lat, lon, blade_on: false, speed: 50 })),
      }
      this.savedJobs.push(job)
      target.saved = { type: 'job', id: job.id, name }
    } else {
      // save_zone_to_map: added under its own id (a second save of the same recording replaces
      // only itself). An existing boundary is never replaced; overlapping one is refused above.
      const map = this.map()
      const id = `teach-${target.id}`
      const coords = review.geometry.map(([lat, lon]) => [lon, lat])
      map.zones = [
        ...(map.zones ?? []).filter((z: any) => z.zone_id !== id),
        {
          zone_id: id,
          zone_type: target.kind,
          name,
          geometry: { type: 'Polygon', coordinates: [[...coords, coords[0]]] },
        },
      ]
      target.saved = { type: 'zone', id, name }
    }
    target.state = 'saved'
    this.activeId = null
    return { status: 200, payload: { saved: target.saved, review } }
  }
}

// --- recorded tracks a spec can feed ----------------------------------------------------------
const offset = (o: LL, eastM: number, northM: number): LL => [
  o[0] + northM / M_PER_DEG,
  o[1] + eastM / (M_PER_DEG * Math.cos((o[0] * Math.PI) / 180)),
]
/** Samples along straight legs between corners (metres east/north of the origin), every `step` metres. */
export function driveLegs(
  origin: LL,
  corners: XY[],
  opts: {
    step?: number
    quality?: (i: number, total: number) => Pick<DriveSample, 'rtk' | 'accuracy_m' | 'stale'>
  } = {}
): DriveSample[] {
  const step = opts.step ?? 0.1
  const out: Array<[number, number]> = []
  for (let c = 0; c < corners.length - 1; c++) {
    const [ax, ay] = corners[c]
    const [bx, by] = corners[c + 1]
    const n = Math.max(1, Math.round(Math.hypot(bx - ax, by - ay) / step))
    for (let i = 0; i < n; i++) out.push([ax + ((bx - ax) * i) / n, ay + ((by - ay) * i) / n])
  }
  out.push(corners[corners.length - 1])
  return out.map(([e, n], i) => {
    const [lat, lon] = offset(origin, e, n)
    return {
      lat,
      lon,
      ...(opts.quality?.(i, out.length) ?? { rtk: 'fixed' as const, accuracy_m: 0.014 }),
    }
  })
}
/** A clean lap of a 12 x 8 m rectangle that ends 0.3 m short of its start. */
export const cleanBoundary = (origin: LL) =>
  driveLegs(origin, [
    [0, 0],
    [12, 0],
    [12, 8],
    [0, 8],
    [0, 0.3],
  ])
/** A figure of eight: the second half crosses the first. */
export const figureEight = (origin: LL) =>
  driveLegs(origin, [
    [0, 0],
    [10, 8],
    [10, 0],
    [0, 8],
    [0, 0.3],
  ])
/** The clean lap, with RTK float (0.12 m) along the far side. */
export const boundaryWithFloat = (origin: LL) =>
  driveLegs(
    origin,
    [
      [0, 0],
      [12, 0],
      [12, 8],
      [0, 8],
      [0, 0.3],
    ],
    {
      quality: (i, total) =>
        i > total * 0.35 && i < total * 0.55
          ? { rtk: 'float', accuracy_m: 0.12 }
          : { rtk: 'fixed', accuracy_m: 0.014 },
    }
  )
