// The cut-line card on /ai (GET /api/v2/ai/cutline, and the alta_cutline entry of the
// telemetry.detections topic): the backend's report in its own terms, an untrained model and a
// missing camera calibration said as such, and the grid drawn with the fitted line.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import CutlineCard from '@/components/ai/CutlineCard.vue'
import apiClient from '@/services/api'

const URL = '/api/v2/ai/cutline'
// backend/src/services/cutline_service.py: listening, nothing received yet.
const NEVER = {
  id: 'alta_cutline',
  online: false,
  advisory: true,
  delegate: null,
  age_ms: null,
  trained: null,
  model_id: null,
  infer_ms: null,
  grid: null,
  cells: '',
  shares: null,
  boundary: null,
  boundary_detail: 'No fresh frame.',
  ground: null,
  ground_detail: 'No fresh frame.',
  accepted: 0,
  rejected: 0,
  last_rejection: null,
  detail: 'Listening on 10.73.56.1:47803; no cut-line frame from 10.73.56.2 yet.',
}
/** A 4 x 4 grid, every cell at confidence level 3: one hex digit per cell, level << 2 | code. */
const grid4 = (code: (r: number, c: number) => number) =>
  Array.from({ length: 16 }, (_, i) => (12 | code(Math.floor(i / 4), i % 4)).toString(16)).join('')
const ONLINE = {
  ...NEVER,
  online: true,
  delegate: 'npu',
  age_ms: 140,
  trained: true,
  model_id: 'a1b2c3d4',
  infer_ms: 9,
  grid: [4, 4],
  cells: grid4((_r, c) => (c < 2 ? 0 : 1)),
  shares: { cut: 0.5, uncut: 0.5, not_grass: 0 },
  boundary: {
    uncut_side: 'right',
    top: [0.5, 0],
    bottom: [0.5, 1],
    x_at_frame_bottom: 0.5,
    slope: 0,
    rows_used: 4,
    rows_with_candidates: 4,
    residual_cells: 0,
    side_agreement: 1,
  },
  boundary_detail: 'Line through 4 rows.',
  ground_detail: 'The camera is not calibrated (camera.intrinsics in config/cutline.yaml).',
  accepted: 12,
  detail: '4 x 4 cells on the NPU (trained model), frame 140 ms old.',
}

interface WsMock {
  __wsMockInstances: Array<{ instance: { __emit: (topic: string, payload: unknown) => void } }>
}
// tests/vitest.setup.ts records every useWebSocket() instance on globalThis; its type is not exported.
const wsMock = globalThis as unknown as WsMock

let wrapper: VueWrapper | null = null
const get = apiClient.get as unknown as { mockImplementation: (fn: (url: string) => unknown) => void }
function card(): VueWrapper {
  if (!wrapper) throw new Error('the card is not mounted')
  return wrapper
}
const text = (id: string) => card().get(`[data-testid="${id}"]`).text()
const has = (id: string) => card().find(`[data-testid="${id}"]`).exists()

function answer(body: unknown) {
  get.mockImplementation(async (url: string) => {
    if (url !== URL) throw new Error(`unexpected ${url}`)
    if (body instanceof Error) throw body
    return { data: body }
  })
}

const drawn = { fills: 0, strokes: 0 }
beforeEach(() => {
  drawn.fills = 0
  drawn.strokes = 0
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation((() => ({
    clearRect: () => undefined,
    fillRect: () => {
      drawn.fills += 1
    },
    beginPath: () => undefined,
    moveTo: () => undefined,
    lineTo: () => undefined,
    stroke: () => {
      drawn.strokes += 1
    },
    globalAlpha: 1,
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
  })) as never)
})
afterEach(() => {
  wrapper?.unmount()
  wrapper = null
  vi.restoreAllMocks()
})

async function mountCard(body: unknown) {
  answer(body)
  wrapper = mount(CutlineCard)
  await flushPromises()
}

describe('Cut-line card', () => {
  it('never reported: says so, with the receiver\'s own detail and no picture', async () => {
    await mountCard(NEVER)
    expect(text('cutline-badge')).toContain('Never reported')
    expect(text('cutline-line')).toBe('No fresh frame.')
    expect(text('cutline-shares')).toBe('none shown while offline')
    expect(text('cutline-note')).toContain('no cut-line frame from 10.73.56.2 yet')
    expect(has('cutline-grid')).toBe(false)
  })

  it('online and trained: the line in the frame, why it is not on the ground, and the grid drawn', async () => {
    await mountCard(ONLINE)
    expect(text('cutline-badge')).toContain('Online')
    expect(text('cutline-model')).toBe('a1b2c3d4 (trained)')
    expect(text('cutline-shares')).toBe('cut 50 % · uncut 50 % · not grass 0 %')
    expect(text('cutline-line')).toContain('uncut grass on the right')
    expect(text('cutline-line')).toContain("50 % across at the frame's bottom (4 rows")
    expect(text('cutline-ground')).toBe('The camera is not calibrated (camera.intrinsics in config/cutline.yaml).')
    expect(card().get('[data-testid="cutline-grid"]').attributes('aria-label')).toContain('uncut grass on the right')
    expect(drawn.fills).toBe(16)
    expect(drawn.strokes).toBe(1)
  })

  it('an untrained model is a warning, and the note says what its cells mean', async () => {
    await mountCard({ ...ONLINE, trained: false, boundary: null, boundary_detail: 'The model on the Alta is untrained (its sidecar says so): no line is fitted.' })
    expect(text('cutline-badge')).toContain('Untrained model')
    expect(text('cutline-model')).toBe('a1b2c3d4 (untrained)')
    expect(text('cutline-line')).toContain('untrained')
    expect(text('cutline-note')).toContain('only show that the path works')
    expect(drawn.strokes).toBe(0)
  })

  it('a measured camera puts the line on the ground', async () => {
    const ground = { look_ahead_m: 1, lateral_m: -0.234, heading_deg: 2.04, near: [0.4, -0.2], far: [2, -0.25] }
    await mountCard({ ...ONLINE, ground, ground_detail: 'On the ground.' })
    expect(text('cutline-ground')).toBe('0.23 m right at 1.0 m ahead, heading 2.0°')
  })

  it('the telemetry.detections topic replaces the entry', async () => {
    await mountCard(NEVER)
    const entries = wsMock.__wsMockInstances
    entries[entries.length - 1].instance.__emit('telemetry.detections', { id: 'alta_npu', alta_cutline: ONLINE })
    await flushPromises()
    expect(text('cutline-badge')).toContain('Online')
    expect(text('cutline-link')).toBe('12 frames accepted, 0 rejected')
  })

  it('a failed read is an error with Retry; an answer that is not a report is said', async () => {
    await mountCard(new Error('Network Error'))
    expect(has('cutline-error')).toBe(true)
    expect(has('cutline-retry')).toBe(true)
    card().unmount()
    await mountCard({ detectors: [] })
    expect(text('cutline-error')).toContain('not with a cut-line report')
  })
})
