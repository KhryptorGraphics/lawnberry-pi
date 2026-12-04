import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

// GET /api/v2/coverage/patterns and POST /api/v2/coverage/preview, with the rules of
// backend/src/api/routers/coverage.py and the scanline planner of nav/coverage_planner.py,
// ported line for line so the numbers move with the parameters as they do on the mower.

type LatLng = [number, number]
type Interval = [number, number]

const DEFAULT_SWATH_M = 0.6
const DEFAULT_OVERLAP = 0.1
const MAX_ROWS = 2000
const MAX_WAYPOINTS = 2000
const MAX_PREVIEW_POINTS = 5000
const MIN_AREA_M2 = 1.0
const SPEED: [number, number] = [0.1, 3.0]
const SWATH: [number, number] = [0.1, 3.0]
const KNOWN_KEYS = new Set([
  'zone_id',
  'pattern',
  'spacing_m',
  'overlap',
  'angle_deg',
  'ground_speed_ms',
  'swath_m',
])

const param = (
  name: string,
  min: number,
  max: number,
  def: number,
  unit: string,
  description: string
) => ({
  name,
  min,
  max,
  default: def,
  unit,
  description,
})

// On this mock host shapely is not installed, so that row is unavailable with the real reason.
const REGISTRY = [
  {
    id: 'serpentine',
    name: 'Parallel passes (serpentine)',
    available: true,
    used_by_missions: true,
    previewable: true,
    parameters: [
      param(
        'spacing_m',
        0.1,
        5.0,
        Math.round(DEFAULT_SWATH_M * (1 - DEFAULT_OVERLAP) * 1000) / 1000,
        'm',
        'Distance between passes. When omitted it is swath_m x (1 - overlap).'
      ),
      param(
        'angle_deg',
        -180.0,
        180.0,
        0.0,
        'deg',
        'Pass direction; 0 runs east-west. The mission pipeline always uses 0.'
      ),
      param(
        'overlap',
        0.0,
        0.5,
        DEFAULT_OVERLAP,
        'fraction',
        'Fraction of the swath each pass overlaps the last. Ignored if spacing_m is set.'
      ),
    ],
  },
  {
    id: 'boustrophedon_shapely',
    name: 'Parallel passes (shapely clipping)',
    available: false,
    reason: "The 'shapely' package is not installed on this host.",
    used_by_missions: false,
    previewable: false,
    parameters: [
      param('swath_width_m', 0.1, 2.0, 0.4, 'm', 'Cutting width (CoverageConfig default).'),
      param('overlap', 0.0, 0.9, 0.1, 'fraction', 'Overlap between passes.'),
      param('heading_deg', -180.0, 180.0, 0.0, 'deg', 'Pass direction.'),
    ],
  },
]

const UNSUPPORTED = [
  { name: 'headland_passes', reason: 'The planner has no headland pass.' },
  {
    name: 'turn_radius',
    reason: 'Passes are straight lines joined by straight moves; turns are not modelled.',
  },
]

class PreviewError extends Error {
  readonly code: string
  readonly field: string | null
  constructor(code: string, field: string | null, message: string) {
    super(message)
    this.code = code
    this.field = field
  }
}

const rad = (d: number) => (d * Math.PI) / 180

function haversine(a: LatLng, b: LatLng): number {
  const dphi = rad(b[0] - a[0])
  const dl = rad(b[1] - a[1])
  const h =
    Math.sin(dphi / 2) ** 2 + Math.cos(rad(a[0])) * Math.cos(rad(b[0])) * Math.sin(dl / 2) ** 2
  return 6371000 * 2 * Math.atan2(Math.sqrt(h), Math.sqrt(1 - h))
}

function areaM2(ring: LatLng[]): number {
  if (ring.length < 3) return 0
  const [lat0, lng0] = ring[0]
  const ky = 111320
  const kx = ky * Math.cos(rad(lat0))
  const pts = ring.map(([lat, lng]) => [(lng - lng0) * kx, (lat - lat0) * ky])
  let twice = 0
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length
    twice += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
  }
  return Math.abs(twice) / 2
}

// ponytail: plain ray casting; the backend also counts a point on an edge as inside.
function inside(p: LatLng, poly: LatLng[]): boolean {
  let hit = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [yi, xi] = poly[i]
    const [yj, xj] = poly[j]
    if (yi > p[0] !== yj > p[0] && p[1] < ((xj - xi) * (p[0] - yi)) / (yj - yi) + xi) hit = !hit
  }
  return hit
}

function crossings(poly: LatLng[], y: number): number[] {
  const xs: number[] = []
  for (let i = 0; i < poly.length; i++) {
    const [y1, x1] = poly[i]
    const [y2, x2] = poly[(i + 1) % poly.length]
    if (y1 === y2) continue
    if (!(y >= Math.min(y1, y2) && y < Math.max(y1, y2))) continue
    xs.push(x1 + ((y - y1) / (y2 - y1)) * (x2 - x1))
  }
  return xs.sort((a, b) => a - b)
}

function pairs(xs: number[]): Interval[] {
  const out: Interval[] = []
  for (let i = 0; i + 1 < xs.length; i += 2) if (xs[i + 1] > xs[i]) out.push([xs[i], xs[i + 1]])
  return out
}

function subtract(source: Interval[], holes: Interval[][]): Interval[] {
  let result = source.slice()
  for (const holeList of holes) {
    const next: Interval[] = []
    for (const [a, b] of result) {
      let cur: Interval[] = [[a, b]]
      for (const [h1, h2] of holeList) {
        const tmp: Interval[] = []
        for (const [s1, s2] of cur) {
          if (h2 <= s1 || h1 >= s2) tmp.push([s1, s2])
          else {
            if (h1 > s1) tmp.push([s1, Math.min(h1, s2)])
            if (h2 < s2) tmp.push([Math.max(h2, s1), s2])
          }
        }
        cur = tmp.filter(([x1, x2]) => x2 > x1)
      }
      next.push(...cur)
    }
    next.sort((p, q) => p[0] - q[0])
    const merged: Interval[] = []
    for (const seg of next) {
      const last = merged[merged.length - 1]
      if (!last) merged.push(seg)
      else if (Math.abs(seg[0] - last[1]) < 1e-12) last[1] = seg[1]
      else if (seg[0] > last[1]) merged.push(seg)
    }
    result = merged
  }
  return result
}

function rotate(points: LatLng[], pivot: LatLng, deg: number): LatLng[] {
  const [lat0, lng0] = pivot
  const coslat = Math.cos(rad(lat0)) || 1e-9
  const c = Math.cos(rad(deg))
  const s = Math.sin(rad(deg))
  return points.map(([lat, lng]) => {
    const x = (lng - lng0) * coslat
    const y = lat - lat0
    return [lat0 + x * s + y * c, lng0 + (x * c - y * s) / coslat]
  })
}

/** nav/coverage_planner.plan_coverage: (path, rows, length of the passes). */
function planCoverage(
  boundary: LatLng[],
  holes: LatLng[][],
  spacing: number,
  angle: number
): [LatLng[], number, number] {
  if (boundary.length < 3) return [[], 0, 0]
  if (Math.abs(angle) > 1e-6) {
    const pivot: LatLng = [
      boundary.reduce((t, p) => t + p[0], 0) / boundary.length,
      boundary.reduce((t, p) => t + p[1], 0) / boundary.length,
    ]
    const [path, rows, len] = planCoverage(
      rotate(boundary, pivot, -angle),
      holes.map((h) => rotate(h, pivot, -angle)),
      spacing,
      0
    )
    return [rotate(path, pivot, angle), rows, len]
  }
  const ys = boundary.map((p) => p[0])
  const yMax = Math.max(...ys)
  const dy = (spacing <= 0 ? 0.6 : spacing) / 111320
  const path: LatLng[] = []
  let rows = 0
  let length = 0
  for (let y = Math.min(...ys); y <= yMax + 1e-12 && rows < MAX_ROWS; y += dy) {
    let iv = pairs(crossings(boundary, y))
    if (holes.length)
      iv = subtract(
        iv,
        holes.map((h) => pairs(crossings(h, y)))
      )
    const ordered =
      rows % 2 === 0
        ? iv.map(([a, b]) => [a, b])
        : iv
            .slice()
            .reverse()
            .map(([a, b]) => [b, a])
    for (const [xa, xb] of ordered) {
      const a: LatLng = [y, xa]
      const b: LatLng = [y, xb]
      const last = path[path.length - 1]
      if (!last || last[0] !== a[0] || last[1] !== a[1]) path.push(a)
      path.push(b)
      length += haversine(a, b)
    }
    rows += 1
  }
  return [path, rows, length]
}

function ringOf(zone: any): LatLng[] {
  const coords = zone?.geometry?.coordinates ?? []
  const ring = Array.isArray(coords[0]) && Array.isArray(coords[0][0]) ? coords[0] : coords
  return (ring as unknown[])
    .filter((p): p is number[] => Array.isArray(p) && p.length >= 2)
    .map((p) => [Number(p[1]), Number(p[0])] as LatLng)
}

function num(body: any, key: string, lo: number, hi: number, def: number | null): number | null {
  const v = body[key]
  if (v === null || v === undefined) return def
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi) {
    throw new PreviewError(
      'parameter_out_of_range',
      key,
      `${key} must be a number from ${lo.toFixed(1)} to ${hi.toFixed(1)}.`
    )
  }
  return v
}

export class MockCoverage implements MockFeature {
  /** Every preview body received, for specs that check what the page sent. */
  readonly previews: any[] = []

  private readonly savedMap: () => any

  /** `savedMap` returns the map envelope the mock backend holds (what PUT /map/configuration kept). */
  constructor(savedMap: () => any) {
    this.savedMap = savedMap
  }

  handle(method: HttpMethod, pathname: string, body: any): MockAnswer | null {
    if (method === 'GET' && pathname === '/api/v2/coverage/patterns') {
      return {
        status: 200,
        payload: {
          patterns: REGISTRY,
          unsupported_parameters: UNSUPPORTED,
          note:
            'Missions use only the serpentine planner, with spacing = swath x (1 - overlap) at ' +
            'angle 0. Other patterns are listed for completeness and are not used by missions.',
        },
      }
    }
    if (method === 'POST' && pathname === '/api/v2/coverage/preview') {
      this.previews.push(body)
      try {
        const plan = this.plan(body ?? {})
        return {
          status: 200,
          payload: {
            ok: true,
            plan,
            statement: 'This is a plan, not a recording.',
            generated_at: new Date().toISOString(),
          },
        }
      } catch (e) {
        if (!(e instanceof PreviewError)) throw e
        const errors = [{ code: e.code, field: e.field, message: e.message }]
        return { status: 422, payload: { ok: false, detail: e.message, errors } }
      }
    }
    return null
  }

  private plan(body: any) {
    // 1. the body and the pattern
    if (typeof body !== 'object' || Array.isArray(body)) {
      throw new PreviewError(
        'parameter_out_of_range',
        null,
        'The request body must be a JSON object.'
      )
    }
    for (const key of Object.keys(body)) {
      if (!KNOWN_KEYS.has(key)) {
        const why =
          UNSUPPORTED.find((u) => u.name === key)?.reason ??
          `Supported: ${[...KNOWN_KEYS].sort().join(', ')}.`
        throw new PreviewError(
          'parameter_out_of_range',
          key,
          `Unsupported parameter '${key}'. ${why}`
        )
      }
    }
    const zoneId = body.zone_id ?? null
    if (zoneId !== null && typeof zoneId !== 'string') {
      throw new PreviewError(
        'parameter_out_of_range',
        'zone_id',
        'zone_id must be a string or null.'
      )
    }
    // Absent means serpentine; an explicit null or a non-string is unknown, as in Python.
    const pattern = 'pattern' in body ? body.pattern : 'serpentine'
    const entry = typeof pattern === 'string' ? REGISTRY.find((p) => p.id === pattern) : undefined
    if (!entry) {
      const shown =
        typeof pattern === 'string' ? `'${pattern}'` : pattern === null ? 'None' : String(pattern)
      throw new PreviewError('unknown_pattern', 'pattern', `Unknown pattern ${shown}.`)
    }
    if (!entry.previewable || !entry.available) {
      const why = entry.reason ?? 'the preview supports the serpentine planner only'
      throw new PreviewError(
        'unknown_pattern',
        'pattern',
        `Pattern '${pattern}' cannot be previewed: ${why}`
      )
    }

    // 2. the parameters, in the backend's order
    const overlapIn = num(body, 'overlap', 0, 0.5, null)
    const spacingIn = num(body, 'spacing_m', 0.1, 5.0, null)
    const angle = num(body, 'angle_deg', -180, 180, 0) as number
    const swath = num(body, 'swath_m', ...SWATH, DEFAULT_SWATH_M) as number
    const speed = num(body, 'ground_speed_ms', ...SPEED, 0.8) as number
    const overlap = spacingIn !== null ? null : (overlapIn ?? DEFAULT_OVERLAP)
    const spacing = spacingIn ?? Math.max(swath * (1 - (overlap as number)), 0.1)

    // 3. the saved map
    const map = this.savedMap() ?? {}
    for (const legacy of ['boundaries', 'exclusion_zones']) {
      if (Array.isArray(map[legacy]) ? map[legacy].length : map[legacy]) {
        throw new PreviewError(
          'legacy_map_sections',
          null,
          `The saved map has geometry under '${legacy}', which the planner does not read.`
        )
      }
    }
    const boundaries: Array<{ id: string; ring: LatLng[] }> = []
    const holes: LatLng[][] = []
    for (const zone of map.zones ?? []) {
      if (zone.zone_type !== 'boundary' && zone.zone_type !== 'exclusion') continue
      const ring = ringOf(zone)
      if (ring.length < 3) {
        throw new PreviewError(
          'unreadable_map',
          null,
          `The ${zone.zone_type} zone '${zone.zone_id}' has no usable polygon.`
        )
      }
      if (zone.zone_type === 'boundary') boundaries.push({ id: zone.zone_id, ring })
      else holes.push(ring)
    }
    if (!boundaries.length)
      throw new PreviewError('no_boundary', null, 'The saved map has no boundary zone to plan.')
    const chosen = zoneId === null ? boundaries : boundaries.filter((z) => z.id === zoneId)
    if (!chosen.length)
      throw new PreviewError(
        'zone_not_found',
        'zone_id',
        `No boundary zone has the id '${zoneId}'.`
      )

    // 4. plan each zone
    const notes: string[] = []
    const skipped: Array<[string, string]> = []
    const path: LatLng[] = []
    const used: string[] = []
    let rows = 0
    let length = 0
    let area = 0
    for (const zone of chosen) {
      const gross = areaM2(zone.ring)
      if (gross < MIN_AREA_M2) {
        skipped.push(['zone_too_small', `Zone '${zone.id}' is under 1 m2.`])
        continue
      }
      const within: LatLng[][] = []
      for (const h of holes) {
        const anyIn = h.some((p) => inside(p, zone.ring))
        if (!anyIn && !zone.ring.some((p) => inside(p, h))) continue
        within.push(h)
        if (!h.every((p) => inside(p, zone.ring))) {
          notes.push(
            `An exclusion crosses the boundary of zone '${zone.id}'; it is subtracted in full, so the area may be under-stated.`
          )
        }
      }
      const [zp, zr, zl] = planCoverage(zone.ring, holes, spacing, angle)
      if (zp.length < 2) {
        skipped.push([
          within.length ? 'no_path' : 'zone_too_small',
          `The planner found no pass inside zone '${zone.id}'.`,
        ])
        continue
      }
      if (zr >= MAX_ROWS) {
        notes.push(
          `Zone '${zone.id}' reached the planner's ${MAX_ROWS}-row limit, so the far side of the zone is not planned.`
        )
      }
      path.push(...zp)
      rows += zr
      length += zl
      area += Math.max(gross - within.reduce((t, h) => t + areaM2(h), 0), 0)
      used.push(zone.id)
    }
    if (!path.length) {
      const [code, message] = skipped.find(([c]) => c === 'no_path') ??
        skipped[0] ?? ['no_path', 'The planner produced no path.']
      throw new PreviewError(code, zoneId ? 'zone_id' : null, message)
    }
    for (const [, message] of skipped) notes.push(`Skipped: ${message}`)

    let travel = 0
    for (let i = 1; i < path.length; i++) travel += haversine(path[i - 1], path[i])
    const total = path.length
    const matches =
      angle === 0 &&
      Math.abs(spacing - DEFAULT_SWATH_M * (1 - DEFAULT_OVERLAP)) < 1e-9 &&
      total <= MAX_WAYPOINTS
    if (!matches && total > MAX_WAYPOINTS) {
      notes.push(
        `A mission stops at ${MAX_WAYPOINTS} waypoints; this plan has ${total}, so a mission would cover only the first part of it.`
      )
    }
    if (spacingIn !== null && overlapIn !== null)
      notes.push('overlap was ignored because spacing_m was given.')
    notes.push(
      'Exclusions are subtracted as whole polygons: an exclusion counts in full when any corner lies inside the boundary.'
    )
    notes.push(
      'length_m and estimated_time_s cover the passes only; the short moves between passes are in travel_length_m.'
    )
    if (total > MAX_PREVIEW_POINTS)
      notes.push(`path holds the first ${MAX_PREVIEW_POINTS} of ${total} points.`)
    const r2 = (v: number) => Math.round(v * 100) / 100
    return {
      zone_ids: used,
      pattern: 'serpentine',
      parameters: {
        spacing_m: Math.round(spacing * 1e6) / 1e6,
        spacing_source: spacingIn !== null ? 'explicit' : 'swath_m x (1 - overlap)',
        overlap,
        swath_m: swath,
        angle_deg: angle,
        ground_speed_ms: speed,
        max_rows: MAX_ROWS,
      },
      path: path.slice(0, MAX_PREVIEW_POINTS),
      truncated: total > MAX_PREVIEW_POINTS,
      path_points_total: total,
      rows,
      length_m: r2(length),
      travel_length_m: r2(travel),
      area_m2: r2(area),
      estimated_time_s: Math.round((length / speed) * 10) / 10,
      ground_speed_ms: speed,
      matches_mission_path: matches,
      notes: [...new Set(notes)],
    }
  }
}
