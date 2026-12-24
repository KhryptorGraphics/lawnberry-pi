// Settings -> Camera: the picture controls. The card must show what the camera actually
// accepted - a slider whose value the driver refused has to say so, and a camera service that
// is not running has to say that instead of showing five dead sliders.
import { describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import * as api from '@/services/api'
import type { CameraPictureReply } from '@/types/camera'
import CameraPictureCard from '@/components/controls/CameraPictureCard.vue'

vi.mock('@/services/api', () => ({
  getCameraPicture: vi.fn(),
  setCameraPicture: vi.fn(),
}))

const LIVE: CameraPictureReply = {
  status: 'success',
  available: true,
  controls: { brightness: 0.5, contrast: 0, saturation: -0.25, sharpness: 0, exposure_ev: 1.5, gain: 0, gamma: 0, stereo_brightness: 0 },
  picture_controls: { applied: { brightness: 0.5 }, refused: {} },
}

let wrapper: VueWrapper | null = null

async function mountCard(reply: CameraPictureReply = LIVE) {
  vi.mocked(api.getCameraPicture).mockResolvedValue(reply)
  vi.mocked(api.setCameraPicture).mockClear()
  wrapper = mount(CameraPictureCard)
  await flushPromises()
  return wrapper
}

const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()

describe('Camera picture card', () => {
  it('shows the camera’s current values in its own units', async () => {
    await mountCard()
    expect(text('cam-exposure_ev-value')).toBe('+1.5 EV')
    expect(text('cam-brightness-value')).toBe('0.50')
    expect(text('cam-saturation-value')).toBe('-0.25')
    expect((wrapper!.get('[data-testid="cam-exposure_ev"]').element as HTMLInputElement).value).toBe(
      '1.5',
    )
  })

  it('applies the sliders and reports what the camera accepted', async () => {
    await mountCard()
    vi.mocked(api.setCameraPicture).mockResolvedValue({
      ...LIVE,
      controls: { ...LIVE.controls, brightness: 0.2 },
      picture_controls: { applied: { brightness: 0.2 }, refused: {} },
    })
    await wrapper!.get('[data-testid="cam-brightness"]').setValue('0.2')
    await wrapper!.get('[data-testid="camera-picture-apply"]').trigger('click')
    await flushPromises()

    // Only the slider the operator moved is sent: one device's control never rewrites the rest.
    expect(vi.mocked(api.setCameraPicture)).toHaveBeenCalledWith({ brightness: 0.2 })
    expect(text('camera-picture-message')).toContain('Applied to the running camera')
  })

  it('names every control the driver refused, with its reason', async () => {
    await mountCard({
      ...LIVE,
      picture_controls: {
        applied: { brightness: 0.5 },
        refused: { exposure_ev: 'the USB pair meters automatically and its V4L2 exposure is not in EV' },
      },
    })
    const refused = text('camera-picture-refused')
    expect(refused).toContain('exposure_ev')
    expect(refused).toContain('not in EV')
  })

  it('says the camera service is not running instead of showing dead sliders', async () => {
    await mountCard({
      status: 'unavailable',
      available: false,
      detail: 'The camera service is not running on this machine.',
      controls: {},
      picture_controls: {},
    })
    expect(text('camera-picture-unavailable')).toContain('not running')
    expect(wrapper!.find('[data-testid="cam-brightness"]').exists()).toBe(false)
    expect(wrapper!.find('[data-testid="camera-picture-apply"]').exists()).toBe(false)
  })

  it('neutral puts every control back to 0 and applies it', async () => {
    await mountCard()
    vi.mocked(api.setCameraPicture).mockResolvedValue(LIVE)
    await wrapper!.get('[data-testid="camera-picture-reset"]').trigger('click')
    await flushPromises()
    expect(vi.mocked(api.setCameraPicture)).toHaveBeenCalledWith({
      brightness: 0,
      contrast: 0,
      saturation: 0,
      sharpness: 0,
      exposure_ev: 0,
      gain: 0,
      gamma: 0,
      stereo_brightness: 0,
    })
  })

  it('sends the stereo slider alone, independent of PiCam2', async () => {
    await mountCard()
    vi.mocked(api.setCameraPicture).mockResolvedValue({
      ...LIVE,
      controls: { ...LIVE.controls, stereo_brightness: -0.3 },
    })
    await wrapper!.get('[data-testid="cam-stereo_brightness"]').setValue('-0.3')
    await wrapper!.get('[data-testid="camera-picture-apply"]').trigger('click')
    await flushPromises()

    expect(vi.mocked(api.setCameraPicture)).toHaveBeenCalledWith({ stereo_brightness: -0.3 })
  })

  it('does not invent a write when nothing is dirty', async () => {
    await mountCard()
    await wrapper!.get('[data-testid="camera-picture-apply"]').trigger('click')
    await flushPromises()
    expect(vi.mocked(api.setCameraPicture)).not.toHaveBeenCalled()
    expect(text('camera-picture-message')).toContain('No change')
  })

  it('shows a declined acknowledgement as a fault, not as saved', async () => {
    await mountCard()
    vi.mocked(api.setCameraPicture).mockResolvedValue({
      ...LIVE,
      status: 'error',
      detail: 'the stereo camera is not open, so stereo_brightness was not applied',
      controls: { ...LIVE.controls },
    })
    await wrapper!.get('[data-testid="cam-stereo_brightness"]').setValue('-0.3')
    await wrapper!.get('[data-testid="camera-picture-apply"]').trigger('click')
    await flushPromises()

    expect(text('camera-picture-message')).toContain('stereo camera is not open')
    expect(wrapper!.get('[data-testid="camera-picture-message"]').attributes('data-tone')).toBe(
      'fault',
    )
  })

  it("a refused request shows the backend's sentence", async () => {
    await mountCard()
    vi.mocked(api.setCameraPicture).mockRejectedValue({
      isAxiosError: true,
      response: { status: 503, data: { detail: 'the camera refused it' }, headers: {} },
    })
    await wrapper!.get('[data-testid="cam-brightness"]').setValue('0.2')
    await wrapper!.get('[data-testid="camera-picture-apply"]').trigger('click')
    await flushPromises()
    expect(text('camera-picture-message')).toContain('the camera refused it')
    expect(wrapper!.get('[data-testid="camera-picture-message"]').attributes('data-tone')).toBe(
      'fault',
    )
  })
})
