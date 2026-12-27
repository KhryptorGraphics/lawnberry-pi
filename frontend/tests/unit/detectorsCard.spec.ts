// The detectors card on /ai (GET /api/v2/ai/detectors, topic telemetry.detections): both
// detectors said in the backend's own terms, which camera and model each reads, and honest
// states for offline, never reported, stale and zero detections (neither healthy nor broken; a
// dark picture is told from an empty one only for the Hailo).
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import DetectorsCard from '@/components/ai/DetectorsCard.vue'
import apiClient from '@/services/api'

const URL = '/api/v2/ai/detectors'
// docs/alta-npu-detections.md: the shipped state, nothing analysed and nothing received.
const HAILO_OFF = {
  id: 'hailo',
  online: false,
  state: 'unloaded',
  model: null,
  hardware_available: false,
  error: null,
  detector: { state: 'down', age_s: null },
  frame: null,
  detections: [],
  detections_error: 'No analysed frame yet',
}
const ALTA_NEVER = {
  id: 'alta_npu',
  online: false,
  delegate: null,
  age_ms: null,
  detections: [],
  accepted: 0,
  rejected: 0,
  infer_ms: null,
  last_rejection: null,
  detail: 'Listening on 10.73.56.1:47802; no detection set from 10.73.56.2 yet.',
}
const HAILO_ON = {
  ...HAILO_OFF,
  online: true,
  state: 'active',
  model: 'zoo-yolo26s-coco',
  hardware_available: true,
  detections_error: undefined,
  detector: { state: 'live', age_s: 0.0 },
  frame: { frame_id: 'stereo_left_000412', age_s: 0.04, width: 1280, height: 960, source: 'stereo_left' },
  detections: [
    { class: 'person', confidence: 0.87, bbox: [10, 20, 30, 40] },
    { class: 'dog', confidence: 0.55, bbox: [1, 2, 3, 4] },
  ],
}
const ALTA_ON = {
  ...ALTA_NEVER,
  online: true,
  delegate: 'npu',
  age_ms: 143,
  infer_ms: 42,
  accepted: 1204,
  detections: [{ class_id: 0, score: 75, box: [0, 0.25, 0.5, 1] }],
  detail: '1 detection on the NPU, frame 143 ms old.',
}

// The Thor's stereo layer, as `GET /api/v2/ai/detectors` reports it.
const THOR_NEVER = {
  id: 'thor_stereo',
  online: false,
  age_ms: null,
  obstacles: [],
  detections: [],
  detector: null,
  depth_valid: false,
  calibration_id: '',
}
const THOR_ON = {
  ...THOR_NEVER,
  online: true,
  age_ms: 180,
  obstacles: [{ distance_m: 2.4, bearing_deg: 3.1 }],
  depth_valid: true,
  calibration_id: 'abc123',
  accepted: 9,
  rejected: 0,
}

let wrapper: VueWrapper | null = null
const get = apiClient.get as unknown as { mockImplementation: (fn: (url: string) => unknown) => void }

function answer(body: unknown) {
  get.mockImplementation(async (url: string) => {
    if (url !== URL) throw new Error(`unexpected ${url}`)
    if (body && typeof body === 'object' && 'response' in body) throw body
    return { data: body }
  })
}
async function mountCard(list: unknown[]) {
  answer({ detectors: list })
  wrapper = mount(DetectorsCard)
  await flushPromises()
}
const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()
const has = (id: string) => wrapper!.find(`[data-testid="${id}"]`).exists()
const tone = (id: string) => wrapper!.get(`[data-testid="${id}"]`).attributes('data-tone')

describe('Detectors card', () => {
  beforeEach(() => answer({ detectors: [] }))
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
  })

  it('says which camera and model each detector reads, whatever its state', async () => {
    await mountCard([HAILO_OFF, ALTA_NEVER])
    expect(text('detector-hailo-what')).toBe("Reads the USB stereo camera's left eye (YOLO26s) on the Pi's Hailo.")
    expect(text('detector-alta_npu-what')).toContain('Pi Camera v2 stream')
    expect(text('detector-alta_npu-what')).toContain('Libre Alta')
  })

  it('shipped state: Hailo down with what the camera service says and why, Alta never reported', async () => {
    await mountCard([HAILO_OFF, ALTA_NEVER])
    expect(text('detector-hailo-badge')).toContain('Down')
    expect(tone('detector-hailo-badge')).toBe('warn')
    expect(text('detector-hailo-service')).toBe('unloaded')
    expect(text('detector-hailo-model')).toBe('not reported')
    expect(text('detector-hailo-hardware')).toBe('Not present')
    expect(text('detector-hailo-count')).toBe('not reported')
    expect(text('detector-hailo-note')).toBe('No analysed frame yet')
    expect(text('detector-alta_npu-badge')).toContain('Never reported')
    expect(tone('detector-alta_npu-badge')).toBe('unknown')
    expect(text('detector-alta_npu-age')).toBe('none received')
    expect(text('detector-alta_npu-count')).toBe('none shown while offline')
    expect(text('detector-alta_npu-note')).toBe(ALTA_NEVER.detail)
  })

  it('names the Alta NPU boxes as the backend does, and only those; says which model', async () => {
    const car = { class_id: 2, class: 'car', score: 80, box: [0, 0, 0.5, 0.5] }
    const unused = { class_id: 11, class: null, score: 50, box: [0, 0, 0.5, 0.5] }
    await mountCard([{ ...ALTA_ON, model_id: '32c4', class_list: 'coco', detections: [car, unused] }])
    expect(text('detector-alta_npu-model')).toBe('32c4 (coco names)')
    expect(text('detector-alta_npu-count')).toBe('2 detections: car 80 %, class 11 50 %')
  })

  it('a detector that says neither model nor list: unknown model, class ids', async () => {
    await mountCard([ALTA_ON])
    expect(text('detector-alta_npu-model')).toBe('unknown model')
    expect(text('detector-alta_npu-count')).toBe('1 detection: class 0 75 %')
  })

  it('both online: model, ages, counts and the boxes found', async () => {
    await mountCard([HAILO_ON, ALTA_ON])
    expect(text('detector-hailo-badge')).toContain('Live')
    expect(tone('detector-hailo-badge')).toBe('ok')
    expect(text('detector-hailo-model')).toBe('zoo-yolo26s-coco')
    expect(text('detector-hailo-age')).toBe('0.0 s old')
    expect(text('detector-hailo-size')).toBe('1280 x 960')
    expect(text('detector-hailo-count')).toBe('2 detections: person 87 %, dog 55 %')
    expect(text('detector-alta_npu-badge')).toContain('Online')
    expect(text('detector-alta_npu-delegate')).toBe('NPU')
    expect(text('detector-alta_npu-age')).toBe('143 ms old')
    expect(text('detector-alta_npu-count')).toBe('1 detection: class 0 75 %')
    expect(text('detector-alta_npu-infer')).toBe('42 ms')
    expect(text('detector-alta_npu-link')).toBe('1204 sets accepted, 0 rejected')
    expect(has('detector-hailo-note')).toBe(false)
  })

  it('zero detections while online: neither healthy nor broken, and darkness only where it is known', async () => {
    await mountCard([{ ...HAILO_ON, detections: [] }, { ...ALTA_ON, detections: [] }])
    expect(text('detector-hailo-count')).toBe('0 detections')
    for (const id of ['hailo', 'alta_npu']) {
      const note = text(`detector-${id}-note`)
      expect(note).toContain('No detections.')
      expect(note).toContain('neither a healthy nor a broken reading')
    }
    expect(text('detector-alta_npu-note')).toContain('does not say whether the frame was dark')
    expect(text('detector-hailo-note')).not.toContain('dark')
    expect(text('detector-hailo-badge')).toContain('Live')
  })

  it('a covered lens: the Hailo is stale and says why, and nothing is called "no detections"', async () => {
    const error =
      'the left lens of the stereo camera sees nothing: is it covered, or is it too dark or too bright?'
    const blind = { ...HAILO_ON, online: false, error, detections: [], detector: { state: 'stale', age_s: 4 } }
    await mountCard([{ ...blind, frame: { ...HAILO_ON.frame, age_s: 4 } }, ALTA_NEVER])
    expect(text('detector-hailo-badge')).toContain('Stale')
    expect(text('detector-hailo-note')).toBe(error)
    expect(text('detector-hailo-count')).toBe('not known: the detector is not live')
  })

  it('a hung detector is Stale with its age, never active, and claims no boxes or zero', async () => {
    // The camera service still says `active`: only the age of the last processed frame tells.
    const hung = { ...HAILO_ON, online: false, detector: { state: 'stale', age_s: 5.2 } }
    await mountCard([{ ...hung, frame: { ...HAILO_ON.frame, age_s: 5.2 } }, ALTA_NEVER])
    expect(text('detector-hailo-badge')).toContain('Stale: last frame 5.2 s old')
    expect(wrapper!.get('[data-testid="detector-hailo-badge"]').classes()).toContain('badge--stale')
    expect(text('detector-hailo-count')).toBe('not known: the detector is not live')
    expect(has('detector-hailo-service')).toBe(false)
    expect(text('detector-hailo')).not.toMatch(/\bactive|online|person/i)
  })

  it.each([
    ['down', 'Down: last frame 72 h old', 'warn'],
    ['off', 'Off', 'unknown'],
  ])('a %s detector says so, whatever its last frame showed', async (state, badge, shade) => {
    const gone = { ...HAILO_ON, online: false, detector: { state, age_s: 99999 } }
    await mountCard([{ ...gone, detections: [], frame: { ...HAILO_ON.frame, age_s: 259200 } }])
    expect(text('detector-hailo-badge')).toContain(badge)
    expect(tone('detector-hailo-badge')).toBe(shade)
    expect(text('detector-hailo-count')).toBe('not known: the detector is not live')
    expect(has('detector-hailo-note')).toBe(false)
  })

  it('a simulated Hailo is marked Simulated, and an Alta set that went old is offline with its age', async () => {
    await mountCard([
      { ...HAILO_ON, frame: { ...HAILO_ON.frame, source: 'simulation' } },
      { ...ALTA_ON, online: false, age_ms: 5400, detections: [], detail: 'The last set (NPU) is 5400 ms old: offline after 2000 ms.' },
    ])
    expect(text('detector-hailo-badge')).toContain('Simulated')
    expect(tone('detector-hailo-badge')).toBe('sim')
    expect(text('detector-alta_npu-badge')).toContain('Offline: last set is old')
    expect(text('detector-alta_npu-age')).toBe('5.4 s old')
    expect(text('detector-alta_npu-note')).toBe('The last set (NPU) is 5400 ms old: offline after 2000 ms.')
  })

  it('the backend error and a rejection are shown as sent', async () => {
    await mountCard([
      { ...HAILO_OFF, error: 'HailoRT: device busy', detections_error: undefined },
      { ...ALTA_NEVER, rejected: 9, last_rejection: 'MAC does not match' },
    ])
    expect(text('detector-hailo-note')).toBe('HailoRT: device busy')
    expect(text('detector-alta_npu-note')).toContain('Last rejection: MAC does not match')
  })

  it('a detector the page does not know is listed without claims', async () => {
    await mountCard([{ id: 'thor_remote', online: true }])
    expect(text('detector-thor_remote-badge')).toContain('Online')
    expect(text('detector-thor_remote-what')).toBe('A detector this page has no description for.')
    expect(wrapper!.text()).not.toContain('YOLO26s')
  })

  it('the WebSocket topic replaces the Alta entry only, at once', async () => {
    await mountCard([HAILO_ON, ALTA_NEVER])
    const entries = (globalThis as unknown as { __wsMockInstances: Array<{ instance: { __emit: (t: string, p: unknown) => void } }> })
      .__wsMockInstances
    entries[entries.length - 1].instance.__emit('telemetry.detections', ALTA_ON)
    await flushPromises()
    expect(text('detector-alta_npu-badge')).toContain('Online')
    expect(text('detector-alta_npu-count')).toBe('1 detection: class 0 75 %')
    expect(text('detector-hailo-model')).toBe('zoo-yolo26s-coco')
  })

  it("says the property's name for the GPU machine, also after a WebSocket update", async () => {
    answer({ detectors: [HAILO_ON, THOR_NEVER], gpu_host_name: 'V100 server' })
    wrapper = mount(DetectorsCard)
    await flushPromises()
    // The WebSocket mock of tests/setup keeps every instance it made here.
    const mocks = globalThis as unknown as { __wsMockInstances: Array<{ instance: { __emit: (t: string, p: unknown) => void } }> }
    const socket = mocks.__wsMockInstances[mocks.__wsMockInstances.length - 1].instance
    const reasons = ['V100 server stereo: obstacle 1.20 m ahead of the front edge, cap 0.40 m/s']
    const guard = { enabled: true, hold: false, speed_cap_mps: 0.4, lever_cap: 0.5, reasons }
    socket.__emit('telemetry.detections', { ...ALTA_ON, thor_stereo: { ...THOR_ON, guard } })
    await flushPromises()
    expect(text('detector-thor_stereo-badge')).toContain('Online')
    expect(text('detector-thor_stereo-why')).toBe('Obstacle 1.20 m ahead of the front edge, cap 0.40 m/s.')
    const card = wrapper.text()
    expect(card).toContain('V100 server stereo (depth)')
    expect(card).toContain('the V100 server stereo obstacle guard')
    expect(card).not.toContain('Thor')
  })

  it('the same topic carries the Thor stereo entry, so neither card freezes', async () => {
    await mountCard([HAILO_ON, ALTA_NEVER, THOR_NEVER])
    expect(text('detector-thor_stereo-badge')).toContain('Never reported')
    const entries = (globalThis as unknown as { __wsMockInstances: Array<{ instance: { __emit: (t: string, p: unknown) => void } }> })
      .__wsMockInstances
    // One message: the Alta's entry, with the Thor's nested under `thor_stereo`.
    entries[entries.length - 1].instance.__emit('telemetry.detections', { ...ALTA_ON, thor_stereo: THOR_ON })
    await flushPromises()
    expect(text('detector-alta_npu-badge')).toContain('Online')
    expect(text('detector-thor_stereo-badge')).toContain('Online')
    expect(text('detector-thor_stereo-nearest')).toBe('2.40 m at 3.1°')
    expect(text('detector-thor_stereo-depth')).toBe('Valid grid')
    expect(text('detector-hailo-model')).toBe('zoo-yolo26s-coco')
  })

  const GUARD = { enabled: true, hold: false, speed_cap_mps: null, lever_cap: null, reasons: [] as string[] }

  it('a guard with no verdict says why, and the card does not call the way clear', async () => {
    const reasons = [
      "thor stereo: no verdict: the mower's front edge is not measured (mount.front_edge_m in this Pi's config/stereo.local.yaml)",
    ]
    await mountCard([{ ...THOR_ON, obstacles: [], guard: { ...GUARD, reasons } }])
    expect(text('detector-thor_stereo-guard')).toBe('no verdict: the ToF guard alone decides')
    expect(text('detector-thor_stereo-why')).toBe(
      "The mower's front edge is not measured (mount.front_edge_m in this Pi's config/stereo.local.yaml)."
    )
    expect(text('detector-thor_stereo-nearest')).toBe('none reported')
  })

  it("shows what the Thor's detector did; only a live one can have seen nothing", async () => {
    const said = async (entry: object) => {
      await mountCard([{ ...THOR_ON, detections: [], ...entry }])
      const value = text('detector-thor_stereo-detector')
      wrapper!.unmount()
      return value
    }
    const live = { state: 'live', reason: null }
    const box = { label: 'person', score: 0.87, distance_m: 3.24 }

    expect(await said({ detector: live, detections: [box] })).toBe('1 detection: person 87 % at 3.2 m')
    expect(await said({ detector: live })).toBe('0 detections')
    const slow = { state: 'live', reason: 'on the processor: 552 MiB of the card are free, 1500 needed' }
    expect(await said({ detector: slow })).toBe(`0 detections (${slow.reason})`)
    expect(await said({ detector: slow, detections: [box] })).toBe(
      `1 detection: person 87 % at 3.2 m (${slow.reason})`
    )
    expect(await said({ detector: { state: 'off', reason: 'yard.onnx does not exist' } })).toBe(
      'Off: yard.onnx does not exist'
    )
    expect(await said({ detector: { state: 'stale', reason: 'the newest detections are 2 s old' } })).toBe(
      'Stale: the newest detections are 2 s old'
    )
    // A Thor that does not say: an empty list is not "nothing seen".
    expect(await said({})).toBe('not reported')
  })

  it('a cap says what it came from', async () => {
    const reasons = ['thor stereo: obstacle 1.20 m ahead of the front edge, cap 0.40 m/s']
    await mountCard([{ ...THOR_ON, guard: { ...GUARD, speed_cap_mps: 0.4, reasons } }])
    expect(text('detector-thor_stereo-guard')).toBe('cap 0.40 m/s')
    expect(text('detector-thor_stereo-why')).toBe('Obstacle 1.20 m ahead of the front edge, cap 0.40 m/s.')
  })

  it('without a fresh result or usable depth the nearest obstacle is not known', async () => {
    await mountCard([{ ...THOR_ON, online: false, age_ms: 4000, obstacles: [], guard: GUARD }])
    expect(text('detector-thor_stereo-nearest')).toBe('not known')
    expect(has('detector-thor_stereo-why')).toBe(false)
    wrapper!.unmount()

    await mountCard([{ ...THOR_ON, depth_valid: false, obstacles: [] }])
    expect(text('detector-thor_stereo-nearest')).toBe('not known')
  })

  it('a failed read is an error with Retry; an answer that is not a list is said', async () => {
    answer({ response: { status: 503, data: { detail: 'camera service down' }, headers: {} } })
    wrapper = mount(DetectorsCard)
    await flushPromises()
    expect(text('detectors-error')).toContain('Could not read the detectors: camera service down')
    expect(has('detector-hailo')).toBe(false)
    answer({ detectors: [HAILO_OFF] })
    await wrapper.get('[data-testid="detectors-retry"]').trigger('click')
    await flushPromises()
    expect(has('detectors-error')).toBe(false)
    expect(text('detector-hailo-badge')).toContain('Down')
    wrapper.unmount()

    answer([])
    wrapper = mount(DetectorsCard)
    await flushPromises()
    expect(text('detectors-error')).toContain('not with a detector list')
  })
})
