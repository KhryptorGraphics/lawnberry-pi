// The stereo camera's feed state machine (composables/useStereoFeed.ts): what the status answers
// mean, when the stream is asked for, and what the operator is told. Only the network boundary
// (apiClient) is faked; timers run on a fake clock.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { effectScope, nextTick, ref } from 'vue'
import { flushPromises } from '@vue/test-utils'
import apiClient from '@/services/api'
import {
  STEREO_BRIGHTNESS_MS,
  STEREO_RECONNECT_MS,
  STEREO_STATUS_POLL_MS,
  meanLuma,
  parseStereoStatus,
  sampleBrightness,
  useStereoFeed,
  type EyeBrightness,
  type StereoView,
} from '@/composables/useStereoFeed'

const serviceStatus = (over: Record<string, unknown> = {}) => ({
  data: {
    status: 'success',
    data: {
      state: 'active',
      error: null,
      device_path: '/dev/video2',
      frame_count: 900,
      width: 2560,
      height: 960,
      eye_width: 1280,
      last_frame_age_s: 0.05,
      ...over,
    },
  },
})

const answers = (...list: unknown[]) => {
  for (const answer of list) apiClient.get.mockResolvedValueOnce(answer)
}

describe('parseStereoStatus', () => {
  it('reads the camera service answer', () => {
    expect(parseStereoStatus(serviceStatus().data)).toEqual({
      state: 'active',
      error: null,
      width: 2560,
      height: 960,
      eyeWidth: 1280,
      frameCount: 900,
      lastFrameAgeS: 0.05,
    })
  })

  it('keeps the failure reason of a camera that is not delivering', () => {
    const parsed = parseStereoStatus(
      serviceStatus({ state: 'failed', error: 'no frame from the stereo camera in 15 reads', width: null })
        .data
    )
    expect(parsed.state).toBe('failed')
    expect(parsed.error).toBe('no frame from the stereo camera in 15 reads')
    expect(parsed.width).toBeNull()
  })

  it('reads an absent camera service as a state, with its detail', () => {
    const parsed = parseStereoStatus({ status: 'unavailable', available: false, detail: 'not running' })
    expect(parsed).toMatchObject({ state: 'unavailable', error: 'not running' })
  })

  it.each([
    [{}, 'was not understood'],
    [null, 'was not understood'],
    [{ status: 'error', error: 'Camera IPC timed out' }, 'Camera IPC timed out'],
    [{ status: 'success', data: { state: 'warming-up' } }, null],
  ])('does not call %j active', (payload, error) => {
    const parsed = parseStereoStatus(payload)
    expect(parsed.state).toBe('unknown')
    if (error) expect(parsed.error).toContain(error)
  })
})

describe('meanLuma', () => {
  it('weights the channels as Rec. 709', () => {
    expect(meanLuma([255, 0, 0, 255])).toBeCloseTo(54.2, 1)
    expect(meanLuma([0, 255, 0, 255])).toBeCloseTo(182.4, 1)
    expect(meanLuma([10, 10, 10, 255, 30, 30, 30, 255])).toBeCloseTo(20, 5)
    expect(meanLuma([])).toBe(0)
  })
})

describe('sampleBrightness', () => {
  const drawn: number[] = []
  let current = 0

  beforeEach(() => {
    drawn.length = 0
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation((() => ({
      drawImage: (_img: unknown, sx: number) => {
        drawn.push(sx)
        current = sx
      },
      // The picture's left half is bright, its right half nearly black.
      getImageData: () => {
        const value = current < 64 ? 200 : 4
        return { data: new Uint8ClampedArray([value, value, value, 255]) }
      },
    })) as never)
  })
  afterEach(() => vi.restoreAllMocks())

  const picture = { naturalWidth: 128, naturalHeight: 48 } as HTMLImageElement

  it('measures each half of a both-eyes picture on its own', () => {
    const eyes = sampleBrightness(picture, 'both')
    expect(drawn).toEqual([0, 64])
    expect(eyes!.left).toBeCloseTo(200, 3)
    expect(eyes!.right).toBeCloseTo(4, 3)
  })

  it('measures the whole picture of one eye, as that eye', () => {
    expect(sampleBrightness(picture, 'left')).toEqual({ left: expect.any(Number), right: null })
    expect(sampleBrightness(picture, 'right')).toEqual({ left: null, right: expect.any(Number) })
  })

  it('measures nothing before a frame has loaded, or when the canvas cannot be read', () => {
    expect(sampleBrightness({ naturalWidth: 0, naturalHeight: 0 } as HTMLImageElement, 'both')).toBeNull()
    vi.mocked(HTMLCanvasElement.prototype.getContext).mockImplementation((() => {
      throw new DOMException('tainted', 'SecurityError')
    }) as never)
    expect(sampleBrightness(picture, 'both')).toBeNull()
  })
})

describe('useStereoFeed', () => {
  const scope = effectScope()
  const sampled = vi.fn<(img: HTMLImageElement, view: StereoView) => EyeBrightness | null>()
  let feed: ReturnType<typeof useStereoFeed>

  function make(options: { sample?: typeof sampled } = {}) {
    feed = scope.run(() =>
      useStereoFeed({ image: ref({} as HTMLImageElement), sample: options.sample ?? sampled })
    )!
    return feed
  }

  /** Start polling and let the first status answer land. */
  async function begin() {
    feed.start()
    await flushPromises()
    await nextTick()
  }

  async function tick(ms: number) {
    await vi.advanceTimersByTimeAsync(ms)
    await nextTick()
  }

  beforeEach(() => {
    vi.useFakeTimers()
    sampled.mockReset()
    sampled.mockReturnValue({ left: 90, right: 60 })
  })
  afterEach(() => {
    feed?.stop()
    vi.useRealTimers()
  })

  it('asks for the stream only once the camera delivers, then reports it live', async () => {
    answers(serviceStatus())
    make()
    expect(feed.statusPending.value).toBe(true)
    expect(feed.streamUrl.value).toBeNull()
    await begin()
    expect(apiClient.get).toHaveBeenCalledWith('/api/v2/camera/stereo/status')
    expect(feed.statusPending.value).toBe(false)
    const url = new URL(feed.streamUrl.value!, 'http://x')
    expect(url.pathname).toBe('/api/v2/camera/stereo/stream.mjpeg')
    expect(Object.fromEntries(url.searchParams)).toMatchObject({ eye: 'both', fps: '10', quality: '70' })
    expect(feed.phase.value).toBe('connecting')

    feed.handleStreamLoad()
    expect(feed.phase.value).toBe('live')
    expect(feed.brightness).toEqual({ left: 90, right: 60 })
  })

  it('measures the brightness again every second while live, and not before a picture', async () => {
    apiClient.get.mockResolvedValue(serviceStatus())
    make()
    await begin()
    await tick(STEREO_BRIGHTNESS_MS * 2)
    expect(sampled).not.toHaveBeenCalled() // no picture yet
    feed.handleStreamLoad()
    sampled.mockClear()
    sampled.mockReturnValue({ left: 12, right: 14 })
    await tick(STEREO_BRIGHTNESS_MS)
    expect(sampled).toHaveBeenCalledTimes(1)
    expect(feed.brightness).toEqual({ left: 12, right: 14 })
  })

  it('calls a nearly black frame a dark scene, not a fault, and only when every eye is dark', async () => {
    apiClient.get.mockResolvedValue(serviceStatus())
    sampled.mockReturnValue({ left: 2.6, right: 3.1 })
    make()
    await begin()
    feed.handleStreamLoad()
    expect(feed.phase.value).toBe('dark')
    expect(feed.status.state).toBe('active')

    sampled.mockReturnValue({ left: 2.6, right: 40 })
    await tick(STEREO_BRIGHTNESS_MS)
    expect(feed.phase.value).toBe('live')
  })

  it.each([
    ['failed', { state: 'failed', error: 'no frame from the stereo camera in 15 reads', width: null, height: null, eye_width: null, last_frame_age_s: null }],
    ['disabled', { state: 'disabled', error: 'the stereo camera is not enabled in config/hardware.yaml', last_frame_age_s: null }],
  ])('does not ask for a stream of a %s camera and says why', async (phase, over) => {
    answers(serviceStatus(over))
    make()
    await begin()
    expect(feed.streamUrl.value).toBeNull()
    expect(feed.phase.value).toBe(phase)
    expect(feed.status.error).toBe(over.error)
  })

  it('reports a missing camera service', async () => {
    answers({ data: { status: 'unavailable', available: false, detail: 'not running' } })
    make()
    await begin()
    expect(feed.phase.value).toBe('unavailable')
    expect(feed.streamUrl.value).toBeNull()
  })

  it.each([
    ['the backend does not answer', () => apiClient.get.mockRejectedValueOnce(new Error('network'))],
    [
      'the status is throttled',
      () => apiClient.get.mockRejectedValueOnce(Object.assign(new Error('429'), { isAxiosError: true, response: { status: 429 } })),
    ],
  ])('says the camera cannot be read when %s', async (_name, arrange) => {
    arrange()
    make()
    await begin()
    expect(feed.phase.value).toBe('unreachable')
    expect(feed.status.state).toBe('unreachable')
    expect(feed.statusPending.value).toBe(false)
  })

  it('withdraws the picture when frames stop, and asks for a new stream when they return', async () => {
    answers(
      serviceStatus(),
      serviceStatus({ last_frame_age_s: 4.2 }), // active, but nothing new for 4.2 s
      serviceStatus({ last_frame_age_s: 0.03 })
    )
    make()
    await begin()
    feed.handleStreamLoad()
    const first = feed.streamUrl.value
    expect(first).not.toBeNull()

    await tick(STEREO_STATUS_POLL_MS)
    expect(feed.delivering.value).toBe(false)
    expect(feed.streamUrl.value).toBeNull() // no frozen picture left on screen
    expect(feed.phase.value).toBe('stale')
    expect(feed.streamState.value).toBe('idle')
    expect(feed.brightness).toEqual({ left: null, right: null })

    await tick(STEREO_STATUS_POLL_MS)
    expect(feed.phase.value).toBe('connecting')
    expect(feed.streamUrl.value).not.toBeNull()
    expect(feed.streamUrl.value).not.toBe(first) // a new request, not the ended stream
  })

  it('asks for the other eye when the view changes', async () => {
    apiClient.get.mockResolvedValue(serviceStatus())
    make()
    await begin()
    feed.handleStreamLoad()
    feed.view.value = 'right'
    await nextTick()
    expect(new URL(feed.streamUrl.value!, 'http://x').searchParams.get('eye')).toBe('right')
    expect(feed.streamState.value).toBe('connecting')
    expect(feed.brightness).toEqual({ left: null, right: null })
  })

  it('shows a refused stream, then asks again while the camera still delivers', async () => {
    apiClient.get.mockResolvedValue(serviceStatus())
    make()
    await begin()
    const first = feed.streamUrl.value
    feed.handleStreamError()
    expect(feed.phase.value).toBe('stream-error')
    await tick(STEREO_RECONNECT_MS)
    expect(feed.phase.value).toBe('connecting')
    expect(feed.streamUrl.value).not.toBe(first)
  })

  it('stops asking the backend once stopped', async () => {
    apiClient.get.mockResolvedValue(serviceStatus())
    make()
    await begin()
    feed.stop()
    apiClient.get.mockClear()
    await tick(STEREO_STATUS_POLL_MS * 5)
    expect(apiClient.get).not.toHaveBeenCalled()
    expect(sampled).not.toHaveBeenCalled()
  })
})
