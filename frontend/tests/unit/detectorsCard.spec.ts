// The detectors card on /ai (GET /api/v2/ai/detectors, topic telemetry.detections): both
// detectors said in the backend's own terms, which camera and model each reads, and honest
// states for offline, never reported, stale and zero detections (the backend does not say
// whether a frame was dark, so zero is neither healthy nor broken).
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
    expect(text('detector-alta_npu-what')).toContain('Pi Camera v2 stream (SSDLite MobileDet)')
    expect(text('detector-alta_npu-what')).toContain('Libre Alta')
  })

  it('shipped state: Hailo offline with its state and why there is nothing, Alta never reported', async () => {
    await mountCard([HAILO_OFF, ALTA_NEVER])
    expect(text('detector-hailo-badge')).toContain('Offline: unloaded')
    expect(tone('detector-hailo-badge')).toBe('warn')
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

  it('both online: model, ages, counts and the boxes found', async () => {
    await mountCard([HAILO_ON, ALTA_ON])
    expect(text('detector-hailo-badge')).toContain('Online')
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

  it('zero detections while online: neither healthy nor broken, and no claim about darkness', async () => {
    await mountCard([{ ...HAILO_ON, detections: [] }, { ...ALTA_ON, detections: [] }])
    expect(text('detector-hailo-count')).toBe('0 detections')
    for (const id of ['hailo', 'alta_npu']) {
      const note = text(`detector-${id}-note`)
      expect(note).toContain('No detections.')
      expect(note).toContain('neither a healthy nor a broken reading')
    }
    expect(text('detector-hailo-badge')).toContain('Online')
  })

  it('a Hailo frame that is old is Stale, and a frame-less active detector is No frame yet', async () => {
    await mountCard([{ ...HAILO_ON, frame: { ...HAILO_ON.frame, age_s: 12 } }, ALTA_NEVER])
    expect(text('detector-hailo-badge')).toContain('Stale')
    expect(wrapper!.get('[data-testid="detector-hailo-badge"]').classes()).toContain('badge--stale')
    expect(text('detector-hailo-age')).toBe('12 s old')
    wrapper!.unmount()
    await mountCard([{ ...HAILO_ON, frame: null, detections: [] }, ALTA_NEVER])
    expect(text('detector-hailo-badge')).toContain('No frame yet')
    expect(tone('detector-hailo-badge')).toBe('unknown')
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
    expect(text('detector-hailo-badge')).toContain('Offline')
    wrapper.unmount()

    answer([])
    wrapper = mount(DetectorsCard)
    await flushPromises()
    expect(text('detectors-error')).toContain('not with a detector list')
  })
})
