// The stereo camera card: what it tells the operator in each state, with only the network
// boundary (apiClient) faked and a canvas stand-in that gives each half of the picture a known
// brightness (jsdom draws nothing).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import apiClient from '@/services/api'
import StereoCameraCard from '@/components/control/StereoCameraCard.vue'
import { STEREO_STATUS_POLL_MS } from '@/composables/useStereoFeed'

let wrapper: VueWrapper | null = null

const status = (over: Record<string, unknown> = {}) => ({
  data: {
    status: 'success',
    data: {
      state: 'active',
      error: null,
      frame_count: 900,
      width: 2560,
      height: 960,
      eye_width: 1280,
      last_frame_age_s: 0.05,
      ...over,
    },
  },
})

async function mountCard(answer: unknown | Error) {
  if (answer instanceof Error) apiClient.get.mockRejectedValue(answer)
  else apiClient.get.mockResolvedValue(answer)
  wrapper = mount(StereoCameraCard, { attachTo: document.body })
  await flushPromises()
  return wrapper
}

const byId = (id: string) => wrapper!.get(`[data-testid="${id}"]`)
const has = (id: string) => wrapper!.find(`[data-testid="${id}"]`).exists()

/** The picture has arrived: its size is set, and the canvas gives `left`/`right` brightness. */
async function showPicture(luma: { left: number; right: number }, size = { width: 128, height: 48 }) {
  let sx = 0
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation((() => ({
    drawImage: (_img: unknown, x: number) => {
      sx = x
    },
    getImageData: () => {
      const value = sx === 0 ? luma.left : luma.right
      return { data: new Uint8ClampedArray([value, value, value, 255]) }
    },
  })) as never)
  const image = byId('stereo-image')
  Object.defineProperty(image.element, 'naturalWidth', { value: size.width, configurable: true })
  Object.defineProperty(image.element, 'naturalHeight', { value: size.height, configurable: true })
  await image.trigger('load')
}

beforeEach(() => vi.useFakeTimers())
afterEach(() => {
  wrapper?.unmount()
  wrapper = null
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe('StereoCameraCard', () => {
  it('says which camera is which', async () => {
    await mountCard(status())
    const text = byId('stereo-which').text()
    expect(text).toContain('stereo camera')
    expect(text).toContain('Hailo detector')
    expect(text).toContain('Pi Camera v2')
    expect(text).toContain('Alta NPU detector')
  })

  it('shows the live stream of both eyes with the state line, resolution and brightness', async () => {
    await mountCard(status())
    const src = byId('stereo-image').attributes('src')!
    expect(src).toContain('/api/v2/camera/stereo/stream.mjpeg?')
    expect(src).toContain('eye=both')
    expect(byId('stereo-badge').text()).toBe('CONNECTING')
    expect(byId('stereo-brightness').text()).toContain('not measured')

    await showPicture({ left: 100, right: 30 })
    expect(byId('stereo-badge').text()).toBe('LIVE')
    expect(has('stereo-overlay')).toBe(false)
    expect(byId('stereo-state').text()).toBe('Active')
    expect(byId('stereo-age').text()).toBe('0.05 s')
    expect(byId('stereo-resolution').text()).toBe('2560×960 (1280×960 per eye)')
    expect(byId('stereo-brightness').text()).toBe('left 100.0 · right 30.0')
  })

  it('switches between the left eye, the right eye and both', async () => {
    await mountCard(status())
    await byId('stereo-eye-right').setValue(true)
    expect(byId('stereo-image').attributes('src')).toContain('eye=right')
    expect(byId('stereo-image').attributes('alt')).toContain('right eye')
    await byId('stereo-eye-left').setValue(true)
    expect(byId('stereo-image').attributes('src')).toContain('eye=left')
    await showPicture({ left: 100, right: 100 }, { width: 64, height: 48 })
    expect(byId('stereo-brightness').text()).toBe('left 100.0')
  })

  it('groups the eye choice as labelled radios a keyboard can reach', async () => {
    await mountCard(status())
    const radios = wrapper!.findAll('input[type="radio"][name="stereo-eye"]')
    expect(radios.map((r) => r.element.parentElement!.textContent!.trim())).toEqual([
      'Left',
      'Right',
      'Both',
    ])
    expect(wrapper!.get('fieldset legend').text()).toBe('Eye shown')
    expect((byId('stereo-eye-both').element as HTMLInputElement).checked).toBe(true)
  })

  it('calls a black frame a dark scene while the camera delivers', async () => {
    await mountCard(status())
    await showPicture({ left: 2.6, right: 3 })
    expect(byId('stereo-badge').text()).toBe('DARK')
    expect(byId('stereo-dark').text()).toContain('the room, not a fault')
    expect(byId('stereo-state').text()).toBe('Active')
    expect(has('stereo-overlay')).toBe(false)
  })

  it('shows what the camera service reports when the camera is failing, without a stream', async () => {
    await mountCard(
      status({
        state: 'failed',
        error: 'no frame from the stereo camera in 15 reads',
        width: null,
        height: null,
        eye_width: null,
        last_frame_age_s: null,
      })
    )
    expect(has('stereo-image')).toBe(false)
    expect(byId('stereo-badge').text()).toBe('FAILED')
    expect(byId('stereo-overlay').text()).toContain('Camera not delivering')
    expect(byId('stereo-overlay-detail').text()).toBe('no frame from the stereo camera in 15 reads')
    expect(byId('stereo-state').text()).toBe('Failed: no frame from the stereo camera in 15 reads')
    expect(byId('stereo-resolution').text()).toBe('—')
    expect(byId('stereo-age').text()).toBe('—')
  })

  it('says a disabled camera is disabled', async () => {
    await mountCard(
      status({ state: 'disabled', error: 'the stereo camera is not enabled in config/hardware.yaml', last_frame_age_s: null })
    )
    expect(byId('stereo-overlay').text()).toContain('Stereo camera disabled')
    expect(byId('stereo-overlay-detail').text()).toContain('config/hardware.yaml')
    expect(has('stereo-retry')).toBe(false)
  })

  it('says the camera service is not running', async () => {
    await mountCard({ data: { status: 'unavailable', available: false, detail: 'The camera service is not running or cannot be reached.' } })
    expect(byId('stereo-overlay').text()).toContain('Camera service not running')
    expect(byId('stereo-state').text()).toBe('Camera service not running')
    expect(has('stereo-image')).toBe(false)
  })

  it('shows no frozen picture when frames stop: it says how old the newest frame is', async () => {
    await mountCard(status())
    await showPicture({ left: 100, right: 30 })
    apiClient.get.mockResolvedValue(status({ last_frame_age_s: 4.2 }))
    await vi.advanceTimersByTimeAsync(STEREO_STATUS_POLL_MS)
    await flushPromises()
    expect(has('stereo-image')).toBe(false)
    expect(byId('stereo-badge').text()).toBe('NO FRAMES')
    expect(byId('stereo-overlay').text()).toContain('No fresh frame')
    expect(byId('stereo-overlay-detail').text()).toContain('4.2 s old')
    expect(byId('stereo-state').text()).toBe('Active, but no fresh frame')
    expect(byId('stereo-brightness').text()).toContain('not measured')
  })

  it('says the status cannot be read when the backend does not answer, and can ask again', async () => {
    await mountCard(new Error('network down'))
    expect(byId('stereo-overlay').text()).toContain('Camera status unavailable')
    expect(byId('stereo-badge').text()).toBe('NO STATUS')

    apiClient.get.mockReset()
    apiClient.get.mockResolvedValue(status())
    await byId('stereo-retry').trigger('click')
    await flushPromises()
    expect(apiClient.get).toHaveBeenCalledWith('/api/v2/camera/stereo/status')
    expect(has('stereo-image')).toBe(true)
  })

  it('shows a refused stream as such, not as a broken picture', async () => {
    await mountCard(status())
    await byId('stereo-image').trigger('error')
    expect(byId('stereo-overlay').text()).toContain('Stream refused')
    expect(byId('stereo-badge').text()).toBe('NO FRAMES')
  })

  it('stops polling when it leaves the page', async () => {
    await mountCard(status())
    wrapper!.unmount()
    wrapper = null
    apiClient.get.mockClear()
    await vi.advanceTimersByTimeAsync(STEREO_STATUS_POLL_MS * 3)
    expect(apiClient.get).not.toHaveBeenCalled()
  })
})
