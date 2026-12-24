// Coverage-plan preview on the Maps page and the Patterns card on Planning: every control
// comes from GET /coverage/patterns, every number from POST /coverage/preview, and every
// refusal is the backend's sentence, placed beside the control it names.
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'

const get = vi.fn()
const post = vi.fn()
vi.mock('@/services/api', () => ({
  default: {
    get: (...a: unknown[]) => get(...a),
    post: (...a: unknown[]) => post(...a),
    put: vi.fn(),
  },
}))

import CoveragePreviewPanel from '@/components/map/CoveragePreviewPanel.vue'
import PatternsCard from '@/components/planning/PatternsCard.vue'
import { useMapStore } from '@/stores/map'
import { usePreferencesStore } from '@/stores/preferences'
import {
  RECORDED_PATH_UNAVAILABLE,
  formatArea,
  formatDuration,
  formatLength,
} from '@/composables/useCoveragePreview'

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

// The shape the real router answers (backend/src/api/routers/coverage.py).
const REGISTRY = {
  patterns: [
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
          5,
          0.54,
          'm',
          'Distance between passes. When omitted it is swath_m x (1 - overlap).'
        ),
        param(
          'angle_deg',
          -180,
          180,
          0,
          'deg',
          'Pass direction; 0 runs east-west. The mission pipeline always uses 0.'
        ),
        param(
          'overlap',
          0,
          0.5,
          0.1,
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
        param('swath_width_m', 0.1, 2, 0.4, 'm', 'Cutting width (CoverageConfig default).'),
      ],
    },
  ],
  unsupported_parameters: [
    { name: 'headland_passes', reason: 'The planner lays as many laps along the edge as the turns of the rows need.' },
    {
      name: 'turn_radius',
      reason: 'The mower turns on the spot between rows; the laps bend as tightly as it fits.',
    },
  ],
  note: 'Missions use only the serpentine planner, with spacing = swath x (1 - overlap) at angle 0. Other patterns are listed for completeness and are not used by missions.',
}

const plan = (over: Record<string, unknown> = {}) => ({
  ok: true,
  statement: 'This is a plan, not a recording.',
  plan: {
    zone_ids: ['boundary_1'],
    pattern: 'serpentine',
    parameters: {
      spacing_m: 0.54,
      spacing_source: 'swath_m x (1 - overlap)',
      overlap: 0.1,
      swath_m: 0.6,
      angle_deg: 0,
      ground_speed_ms: 0.8,
      max_rows: 2000,
    },
    path: [
      [52, 5],
      [52, 5.0003],
      [52.000005, 5.0003],
      [52.000005, 5],
    ],
    truncated: false,
    path_points_total: 4,
    rows: 19,
    length_m: 380,
    travel_length_m: 389.7,
    area_m2: 200,
    mowable_m2: 171,
    cut_m2: 163.3,
    share_percent: 95.5,
    left_out: [],
    summary: 'This mows 95 % of the mowable area (163 of 171 m2).',
    estimated_time_s: 475,
    ground_speed_ms: 0.8,
    matches_mission_path: true,
    notes: [
      'The area subtracts an exclusion as a whole polygon when any corner of it lies inside the zone.',
    ],
    ...over,
  },
})

const refusal = (code: string, field: string | null, message: string) => ({
  response: {
    status: 422,
    data: { ok: false, detail: message, errors: [{ code, field, message }] },
  },
})

function deferred<T>() {
  let resolve!: (v: T) => void
  let reject!: (e: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

let wrapper: VueWrapper | null = null

async function mountPanel(props: { unsaved?: boolean } = {}) {
  const pinia = createPinia()
  setActivePinia(pinia)
  const store = useMapStore()
  store.configuration = {
    config_id: 'default',
    config_version: 1,
    provider: 'osm',
    boundary_zone: {
      id: 'boundary_1',
      name: 'Mowing Boundary',
      zone_type: 'boundary',
      polygon: [
        { latitude: 52, longitude: 5 },
        { latitude: 52, longitude: 5.0003 },
        { latitude: 52.0001, longitude: 5.0003 },
      ],
    },
    exclusion_zones: [],
    mowing_zones: [
      {
        id: 'mow_1',
        name: 'West half',
        zone_type: 'mow',
        polygon: [
          { latitude: 52, longitude: 5 },
          { latitude: 52, longitude: 5.0001 },
          { latitude: 52.0001, longitude: 5.0001 },
        ],
      },
    ],
    markers: [],
    center_point: null,
    zoom_level: 18,
    map_rotation_deg: 0,
    validation_errors: [],
    last_modified: '',
    created_at: '',
  }
  wrapper = mount(CoveragePreviewPanel, {
    props: { unsaved: false, ...props },
    global: { plugins: [pinia] },
  })
  await flushPromises()
  return wrapper
}

const w = () => wrapper!
const byId = (id: string) => w().get(`[data-testid="${id}"]`)
const press = async () => {
  await byId('coverage-preview').trigger('submit')
  await flushPromises()
}
const lastBody = () => post.mock.calls.at(-1)![1]
const paths = () => (w().emitted('path') ?? []).map((e) => e[0] as unknown[])

beforeEach(() => {
  get.mockReset()
  post.mockReset()
  get.mockImplementation(async (url: string) => {
    if (url === '/api/v2/coverage/patterns') return { data: REGISTRY }
    return { data: {} }
  })
  try {
    localStorage.clear()
  } catch {
    /* jsdom */
  }
})
afterEach(() => {
  wrapper?.unmount()
  wrapper = null
  vi.useRealTimers()
})

describe('number formatting', () => {
  it('lengths and areas follow the unit preference, rounded like Planning', () => {
    expect(formatLength(380, 'metric')).toBe('380 m')
    expect(formatLength(12.34, 'metric')).toBe('12.3 m')
    expect(formatLength(380, 'imperial')).toBe('1,247 ft')
    expect(formatArea(200, 'metric')).toBe('200 m²')
    expect(formatArea(200, 'imperial')).toBe('2,153 ft²')
    expect(formatArea(9.5, 'metric')).toBe('9.5 m²')
  })
  it('time is hours and minutes, and under a minute is said', () => {
    expect(formatDuration(30)).toBe('under 1 min')
    expect(formatDuration(475)).toBe('8 min')
    expect(formatDuration(3600 + 5 * 60)).toBe('1 h 5 min')
  })
})

describe('CoveragePreviewPanel', () => {
  it('builds one control per parameter the chosen pattern declares, and none for unsupported ones', async () => {
    await mountPanel()
    for (const name of ['spacing_m', 'angle_deg', 'overlap']) {
      const input = byId(`coverage-param-${name}`)
      expect(input.attributes('placeholder')).toBeDefined()
    }
    expect(byId('coverage-param-spacing_m').attributes('min')).toBe('0.1')
    expect(byId('coverage-param-spacing_m').attributes('max')).toBe('5')
    expect(w().text()).toContain('spacing_m: 0.1 to 5 m, default 0.54 m. Distance between passes.')
    expect(w().find('[data-testid="coverage-param-headland_passes"]').exists()).toBe(false)
    expect(w().find('[data-testid="coverage-param-swath_width_m"]').exists()).toBe(false)
    expect(byId('coverage-unsupported').text()).toContain(
      'Not supported by the planner: headland_passes - The planner lays as many laps along the edge as the turns of the rows need.'
    )
    const options = byId('coverage-pattern').findAll('option')
    expect(options.map((o) => o.text())).toEqual([
      'Parallel passes (serpentine)',
      'Parallel passes (shapely clipping) (not available)',
    ])
    expect(options[1].attributes('disabled')).toBeDefined()
    expect(byId('coverage-unavailable-patterns').text()).toContain(
      "The 'shapely' package is not installed"
    )
    const zones = byId('coverage-zone')
      .findAll('option')
      .map((o) => o.text())
    expect(zones).toEqual(['Whole yard', 'Mowing Boundary', 'West half'])
  })

  it('an available pattern the preview cannot compute is offered disabled, without a made-up reason', async () => {
    get.mockResolvedValue({
      data: {
        ...REGISTRY,
        patterns: [
          REGISTRY.patterns[0],
          { ...REGISTRY.patterns[1], available: true, reason: undefined },
        ],
      },
    })
    await mountPanel()
    expect(byId('coverage-pattern').findAll('option')[1].attributes('disabled')).toBeDefined()
    expect(byId('coverage-unavailable-patterns').text()).toContain(
      'The preview cannot compute this pattern'
    )
  })

  it('sends null for every field left empty, so the backend uses its own defaults', async () => {
    post.mockResolvedValue({ data: plan() })
    await mountPanel()
    await press()
    expect(post).toHaveBeenCalledWith('/api/v2/coverage/preview', {
      zone_id: null,
      pattern: 'serpentine',
      spacing_m: null,
      overlap: null,
      angle_deg: null,
      ground_speed_ms: null,
    })
    await byId('coverage-zone').setValue('boundary_1')
    await byId('coverage-param-spacing_m').setValue('1')
    await byId('coverage-speed').setValue('1.2')
    await press()
    expect(lastBody()).toMatchObject({
      zone_id: 'boundary_1',
      spacing_m: 1,
      overlap: null,
      ground_speed_ms: 1.2,
    })
  })

  it('shows the numbers, the statement, the mission match in words and the notes', async () => {
    post.mockResolvedValue({ data: plan() })
    await mountPanel()
    await press()
    expect(byId('coverage-statement').text()).toBe('This is a plan, not a recording.')
    expect(byId('coverage-rows').text()).toBe('19')
    expect(byId('coverage-length').text()).toBe('380 m')
    expect(byId('coverage-travel').text()).toBe('390 m')
    expect(byId('coverage-area').text()).toContain('200 m²')
    expect(byId('coverage-share').text()).toContain('95.5 % of the mowable area')
    expect(byId('coverage-summary').text()).toBe('This mows 95 % of the mowable area (163 of 171 m2).')
    expect(byId('coverage-time').text()).toBe('8 min at 0.8 m/s')
    expect(byId('coverage-match').text()).toContain(
      'Yes: a mission on the saved map would drive this path.'
    )
    expect(byId('coverage-notes').text()).toContain('subtracts an exclusion as a whole polygon')
    expect(w().find('[data-testid="coverage-truncated"]').exists()).toBe(false)
    expect(paths().at(-1)).toHaveLength(4)
  })

  it('imperial units, a mismatch and a truncated path are each said', async () => {
    post.mockResolvedValue({
      data: plan({ matches_mission_path: false, truncated: true, path_points_total: 8000 }),
    })
    await mountPanel()
    usePreferencesStore().setUnitSystem('imperial')
    await press()
    expect(byId('coverage-length').text()).toBe('1,247 ft')
    expect(byId('coverage-area').text()).toContain('2,153 ft²')
    expect(byId('coverage-match').text()).toContain('No: a mission would drive a different path.')
    expect(byId('coverage-truncated').text()).toContain('first 4 of 8000 points')
  })

  it('says the preview uses the saved map while the editor has unsaved changes', async () => {
    await mountPanel({ unsaved: true })
    expect(byId('coverage-unsaved').text()).toContain('uses the map saved on the mower')
    await w().setProps({ unsaved: false })
    expect(w().find('[data-testid="coverage-unsaved"]').exists()).toBe(false)
  })

  it('re-previews 400 ms after the last change once a first preview exists, not before', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    post.mockResolvedValue({ data: plan() })
    await mountPanel()
    await byId('coverage-param-spacing_m').setValue('1')
    await vi.advanceTimersByTimeAsync(1000)
    expect(post).not.toHaveBeenCalled() // nothing until the first Preview

    await press()
    expect(post).toHaveBeenCalledTimes(1)
    await byId('coverage-param-spacing_m').setValue('1.5')
    await vi.advanceTimersByTimeAsync(200)
    await byId('coverage-param-spacing_m').setValue('2')
    await vi.advanceTimersByTimeAsync(399)
    expect(post).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(1)
    await flushPromises()
    expect(post).toHaveBeenCalledTimes(2)
    expect(lastBody().spacing_m).toBe(2)
  })

  it('keeps one request in flight and drops the answer that is no longer the latest', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const first = deferred<unknown>()
    const second = deferred<unknown>()
    post.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
    await mountPanel()
    await press()
    await byId('coverage-param-spacing_m').setValue('2')
    await vi.advanceTimersByTimeAsync(400)
    expect(post).toHaveBeenCalledTimes(1) // the second waits for the first

    first.resolve({ data: plan({ rows: 19 }) })
    await flushPromises()
    expect(post).toHaveBeenCalledTimes(2)
    expect(w().find('[data-testid="coverage-results"]').exists()).toBe(false) // stale: not shown

    second.resolve({ data: plan({ rows: 5 }) })
    await flushPromises()
    expect(byId('coverage-rows').text()).toBe('5')
  })

  it('a zone change, or Clear, during a request drops its answer and the path', async () => {
    const pending = deferred<unknown>()
    post.mockReturnValueOnce(pending.promise)
    await mountPanel()
    await press()
    await byId('coverage-zone').setValue('boundary_1')
    pending.resolve({ data: plan() })
    await flushPromises()
    expect(w().find('[data-testid="coverage-results"]').exists()).toBe(false)
    expect(paths().every((p) => p.length === 0)).toBe(true)

    post.mockResolvedValue({ data: plan() })
    await press()
    expect(paths().at(-1)).toHaveLength(4)
    await byId('coverage-clear').trigger('click')
    expect(paths().at(-1)).toEqual([])
    expect(w().find('[data-testid="coverage-results"]').exists()).toBe(false)
  })

  it('a refusal after a good preview removes the old path, and auto re-preview stays on', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    post.mockResolvedValueOnce({ data: plan() })
    await mountPanel()
    await press()
    post.mockRejectedValueOnce(
      refusal('parameter_out_of_range', 'spacing_m', 'spacing_m must be a number from 0.1 to 5.0.')
    )
    await byId('coverage-param-spacing_m').setValue('9')
    await vi.advanceTimersByTimeAsync(400)
    await flushPromises()
    expect(byId('coverage-error-spacing_m').text()).toBe(
      'spacing_m must be a number from 0.1 to 5.0.'
    )
    expect(byId('coverage-param-spacing_m').attributes('aria-invalid')).toBe('true')
    expect(paths().at(-1)).toEqual([])

    post.mockResolvedValueOnce({ data: plan() })
    await byId('coverage-param-spacing_m').setValue('1')
    await vi.advanceTimersByTimeAsync(400)
    await flushPromises()
    expect(w().find('[data-testid="coverage-error-spacing_m"]').exists()).toBe(false)
    expect(paths().at(-1)).toHaveLength(4)
  })

  const CASES: Array<[string, string | null, string, string, string]> = [
    [
      'no_boundary',
      null,
      'The saved map has no boundary zone to plan.',
      'coverage-error',
      'Draw and save a boundary first.',
    ],
    [
      'legacy_map_sections',
      null,
      "The saved map has geometry under 'boundaries', which the planner does not read.",
      'coverage-error',
      'old format: edit the boundary in this editor and save it again.',
    ],
    [
      'unreadable_map',
      null,
      'The saved map cannot be read: oops',
      'coverage-error',
      'Save the map again from this editor.',
    ],
    ['zone_too_small', null, "Zone 'dot' is under 1 m2.", 'coverage-error', 'Draw a larger zone'],
    [
      'no_path',
      null,
      "Zone 'lawn' is too narrow to mow.",
      'coverage-error',
      "Zone 'lawn' is too narrow to mow.",
    ],
    [
      'zone_not_found',
      'zone_id',
      "No boundary or mowing zone has the id 'gone'.",
      'coverage-error-zone_id',
      'Save the map, or choose Whole yard.',
    ],
    [
      'unknown_pattern',
      'pattern',
      "Unknown pattern 'spiral'.",
      'coverage-error-pattern',
      'Choose a pattern the preview supports.',
    ],
    [
      'parameter_out_of_range',
      'ground_speed_ms',
      'ground_speed_ms must be a number from 0.1 to 3.0.',
      'coverage-error-ground_speed_ms',
      '',
    ],
    [
      'parameter_out_of_range',
      'swath_m',
      'swath_m must be a number from 0.1 to 3.0.',
      'coverage-error',
      '',
    ],
  ]
  for (const [code, field, message, testid, recovery] of CASES) {
    it(`${code}${field ? ` on ${field}` : ''}: the backend's sentence, then the recovery, in the right place`, async () => {
      post.mockRejectedValue(refusal(code, field, message))
      await mountPanel()
      await press()
      const text = byId(testid).text()
      expect(text).toContain(message)
      if (recovery) expect(text).toContain(recovery)
      expect(byId(testid).attributes('role')).toBe('alert')
      expect(w().findAll('[role="alert"]')).toHaveLength(1)
    })
  }

  it('no answer from the mower is said, never shown as an empty plan', async () => {
    post.mockRejectedValue(new Error('Network Error'))
    await mountPanel()
    await press()
    expect(byId('coverage-error').text()).toContain(
      'Preview not computed: no answer from the mower'
    )
    expect(w().find('[data-testid="coverage-results"]').exists()).toBe(false)
  })

  it('a failed pattern read is an error with Retry, and Retry reads again', async () => {
    get.mockRejectedValueOnce({ response: { status: 404, data: { detail: 'Not Found' } } })
    await mountPanel()
    expect(byId('coverage-load-error').text()).toContain(
      "Could not read the planner's patterns: Not Found"
    )
    expect(w().find('[data-testid="coverage-preview"]').exists()).toBe(false)
    await byId('coverage-load-error').get('button').trigger('click')
    await flushPromises()
    expect(byId('coverage-preview').exists()).toBe(true)
  })
})

describe('PatternsCard', () => {
  async function mountCard() {
    wrapper = mount(PatternsCard, {
      global: { stubs: { RouterLink: { props: ['to'], template: '<a :href="to"><slot /></a>' } } },
    })
    await flushPromises()
    return wrapper
  }

  it('lists the registry: what missions use, what is unavailable and why, parameters and defaults', async () => {
    await mountCard()
    expect(byId('patterns-note').text()).toContain('Missions use only the serpentine planner')
    expect(byId('pattern-serpentine-missions').text()).toBe('Every mission uses this pattern.')
    expect(byId('pattern-serpentine-preview').text()).toBe('Can be previewed on the Maps page.')
    expect(byId('pattern-serpentine').text()).toContain('spacing_m (m): 0.1 to 5, default 0.54.')
    expect(byId('pattern-boustrophedon_shapely-missions').text()).toBe('Not used by missions.')
    expect(byId('pattern-boustrophedon_shapely-preview').text()).toContain('Not available')
    expect(byId('pattern-boustrophedon_shapely-preview').text()).toContain("The 'shapely' package")
    expect(byId('patterns-unsupported').text()).toContain(
      'Not supported by the planner: headland_passes - The planner lays as many laps along the edge as the turns of the rows need.'
    )
    expect(byId('patterns-recorded').text()).toBe(RECORDED_PATH_UNAVAILABLE)
    expect(byId('patterns-maps-link').attributes('href')).toBe('/maps')
    expect(w().text()).not.toMatch(/\d+%/)
  })

  it('drops the recorded-drive sentence once the backend lists such a pattern', async () => {
    const recorded = {
      ...REGISTRY.patterns[0],
      id: 'recorded_path',
      name: 'Replay a recorded drive',
      used_by_missions: false,
    }
    get.mockResolvedValue({ data: { ...REGISTRY, patterns: [...REGISTRY.patterns, recorded] } })
    await mountCard()
    expect(w().find('[data-testid="patterns-recorded"]').exists()).toBe(false)
  })

  it('loading, then an error with Retry, then the list', async () => {
    const slow = deferred<unknown>()
    get.mockReturnValueOnce(slow.promise)
    wrapper = mount(PatternsCard, { global: { stubs: { RouterLink: true } } })
    expect(byId('patterns-loading').text()).toContain("Reading the planner's patterns")
    slow.reject(new Error('Network Error'))
    await flushPromises()
    expect(byId('patterns-error').text()).toContain('no answer from the mower')
    await byId('patterns-error').get('button').trigger('click')
    await flushPromises()
    expect(byId('pattern-serpentine').exists()).toBe(true)
  })

  it('an answer that is not a pattern list is an error; an empty list says so', async () => {
    get.mockResolvedValueOnce({ data: {} })
    await mountCard()
    expect(byId('patterns-error').exists()).toBe(true)
    wrapper!.unmount()
    get.mockResolvedValueOnce({ data: { patterns: [], unsupported_parameters: [], note: '' } })
    await mountCard()
    expect(byId('patterns-empty').text()).toBe('The planner lists no patterns.')
    expect(byId('patterns-recorded').exists()).toBe(true)
  })
})
