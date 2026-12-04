import { describe, it, expect, vi, beforeEach } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'

const get = vi.fn()
const post = vi.fn()
vi.mock('@/services/api', () => ({ default: { get: (...a: unknown[]) => get(...a), post: (...a: unknown[]) => post(...a) } }))

import ImageryPanel from '@/components/map/ImageryPanel.vue'
import { bboxAround, bboxOfPoints, useLocalImagery } from '@/composables/useLocalImagery'

function status(over: Record<string, unknown> = {}) {
  return {
    source: {
      name: 'USDA NAIP aerial imagery (USGS National Map)',
      attribution: 'USDA NAIP, USGS The National Map',
      licence: 'Public domain (US Government work)',
      ground_sample_m: '0.3 to 0.6',
        ground_sample_note: 'varies by state and year',
      coverage: 'United States',
    },
    regions: [],
    cache_bytes: 0,
    job: { state: 'idle', blocks_total: 0, blocks_done: 0, tiles_written: 0, error: null },
    limits: { max_blocks: 64, max_tiles: 1024, max_cache_bytes: 524288000 },
    note: '',
    ...over,
  }
}

const square = [
  { latitude: 38.889, longitude: -77.036 },
  { latitude: 38.889, longitude: -77.034 },
  { latitude: 38.891, longitude: -77.034 },
  { latitude: 38.891, longitude: -77.036 },
]

beforeEach(() => {
  get.mockReset()
  post.mockReset()
  const imagery = useLocalImagery()
  imagery.stopPolling()
  imagery.status.value = null
  imagery.error.value = null
})

describe('imagery boxes', () => {
  it('builds a box of the asked size around a point', () => {
    const [west, south, east, north] = bboxAround(40, -100, 250)
    expect((north - south) * 111_320).toBeCloseTo(500, 0)
    expect((east - west) * 111_320 * Math.cos((40 * Math.PI) / 180)).toBeCloseTo(500, 0)
  })

  it('grows the boundary box by the margin and returns null without points', () => {
    const box = bboxOfPoints(square, 40)!
    expect(box[0]).toBeLessThan(-77.036)
    expect(box[1]).toBeLessThan(38.889)
    expect(box[2]).toBeGreaterThan(-77.034)
    expect(box[3]).toBeGreaterThan(38.891)
    expect(bboxOfPoints([], 40)).toBeNull()
  })
})

describe('ImageryPanel', () => {
  it('names the source and licence and says nothing sharp is held yet', async () => {
    get.mockResolvedValue({ data: status() })
    const wrapper = mount(ImageryPanel, { props: { boundary: [] } })
    await flushPromises()
    expect(wrapper.text()).toContain('USDA NAIP aerial imagery')
    expect(wrapper.text()).toContain('Public domain')
    expect(wrapper.get('[data-testid="imagery-held"]').text()).toBe('No sharp imagery yet')
    expect(wrapper.get('[data-testid="imagery-empty"]').text()).toContain('about 2 m per pixel')
    // No boundary: the boundary button is off and says why.
    const button = wrapper.get('[data-testid="imagery-download-boundary"]')
    expect(button.attributes('disabled')).toBeDefined()
    expect(wrapper.text()).toContain('No boundary is saved yet')
  })

  it('downloads the boundary box with a margin', async () => {
    get.mockResolvedValue({ data: status() })
    post.mockResolvedValue({ data: {} })
    const wrapper = mount(ImageryPanel, { props: { boundary: square } })
    await flushPromises()
    await wrapper.get('[data-testid="imagery-download-boundary"]').trigger('click')
    await flushPromises()
    expect(post).toHaveBeenCalledTimes(1)
    const [url, body] = post.mock.calls[0]
    expect(url).toBe('/api/v2/map/imagery/download')
    expect(body.bbox[0]).toBeLessThan(-77.036)
    expect(body.bbox[3]).toBeGreaterThan(38.891)
    useLocalImagery().stopPolling()
  })

  it('shows the backend refusal next to the action', async () => {
    get.mockResolvedValue({ data: status() })
    post.mockRejectedValue({ response: { status: 422, data: { detail: 'The area is too large: 81 blocks, the limit is 64.' } } })
    const wrapper = mount(ImageryPanel, { props: { boundary: square } })
    await flushPromises()
    await wrapper.get('[data-testid="imagery-download-boundary"]').trigger('click')
    await flushPromises()
    expect(wrapper.get('[data-testid="imagery-start-error"]').text()).toContain('The area is too large')
  })

  it('validates the place before asking the backend', async () => {
    get.mockResolvedValue({ data: status() })
    const wrapper = mount(ImageryPanel, { props: { boundary: [] } })
    await flushPromises()
    await wrapper.get('form').trigger('submit')
    expect(wrapper.get('[data-testid="imagery-place-error"]').text()).toContain('Enter both')
    await wrapper.get('#imagery-lat').setValue('95')
    await wrapper.get('#imagery-lon').setValue('-77')
    await wrapper.get('form').trigger('submit')
    expect(wrapper.get('[data-testid="imagery-place-error"]').text()).toContain('between -85 and 85')
    expect(post).not.toHaveBeenCalled()
  })

  it('shows progress while a download runs, and the reason when it failed', async () => {
    get.mockResolvedValue({
      data: status({ job: { state: 'running', blocks_total: 12, blocks_done: 3, tiles_written: 48, error: null } }),
    })
    const wrapper = mount(ImageryPanel, { props: { boundary: square } })
    await flushPromises()
    expect(wrapper.get('[data-testid="imagery-progress"]').text()).toContain('3 of 12 blocks')
    expect(wrapper.get('[data-testid="imagery-download-boundary"]').attributes('disabled')).toBeDefined()

    get.mockResolvedValue({
      data: status({
        job: { state: 'failed', blocks_total: 12, blocks_done: 3, tiles_written: 48, error: 'The imagery server could not be reached: timeout' },
      }),
    })
    await useLocalImagery().refresh()
    await flushPromises()
    expect(wrapper.get('[data-testid="imagery-failed"]').text()).toContain('could not be reached')
  })

  it('reports what is held and a status that cannot be read', async () => {
    get.mockResolvedValue({
      data: status({
        regions: [{ id: 'a', bbox: [-77.04, 38.88, -77.03, 38.89], zoom: 19, tiles: 64, bytes: 1_048_576, downloaded_at: 'x' }],
        cache_bytes: 1_048_576,
      }),
    })
    const wrapper = mount(ImageryPanel, { props: { boundary: [] } })
    await flushPromises()
    expect(wrapper.get('[data-testid="imagery-held"]').text()).toBe('1 area, 1.0 MB')

    get.mockRejectedValue({ response: { status: 500, data: { detail: 'boom' } } })
    await useLocalImagery().refresh()
    await flushPromises()
    expect(wrapper.get('[data-testid="imagery-error"]').text()).toContain('Could not read the imagery status')
  })
})
