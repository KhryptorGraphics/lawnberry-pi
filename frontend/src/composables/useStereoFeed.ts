// The USB stereo camera's view: a live MJPEG stream of the depth map (the default) or of one eye
// or both, the camera service's own state beside it, and a brightness readout measured on the
// pictured frame.
//
// Which camera this is: the stereo camera (ELP, two eyes) is the camera the Hailo detector reads
// (its left eye). The Pi Camera v2 feed (useCameraFeed.ts) is the one the Alta's NPU detector
// reads. The backend routes are /api/v2/camera/stereo/{status,frame,stream.mjpeg}
// (backend/src/api/routers/camera.py); the camera service alone opens the camera.
//
// The depth view (`eye=depth`) is a colourised disparity map the camera service matches from the
// two eyes only while a stream like this one asks for it, at most `depth.max_fps` times a second.
// It is unrectified and uncalibrated: a relative view, never metres (docs/stereo-depth.md).
//
// Honesty rules the state machine follows: the stream is asked for only while the camera service
// reports `active` with a fresh frame (so a refused stream never shows as a broken picture), the
// picture is withdrawn the moment frames stop (a frozen last frame is never left on screen as
// "live"), a dark frame is reported as a dark scene, not as a fault, and nothing is streamed to a
// page nobody is looking at (a hidden tab closes the stream, and with it the depth matching).
import { computed, reactive, ref, watch, type Ref } from 'vue'
import axios from 'axios'
import { useApiService } from '@/services/api'

export type StereoView = 'depth' | 'left' | 'right' | 'both'

/** The camera service's states, plus the two this page adds: it cannot reach the service
 *  (`unavailable`), or cannot read an answer (`unreachable` / `unknown`). */
export type StereoState =
  | 'active'
  | 'failed'
  | 'disabled'
  | 'unconfigured'
  | 'unavailable'
  | 'unreachable'
  | 'unknown'

/** The camera service's `depth` block: whether the depth view can be asked for, and how the
 *  newest map matched. Every field is null when the service reports none (it predates depth). */
export interface StereoDepthStatus {
  available: boolean | null
  /** Why depth cannot be (or could not be) computed. */
  error: string | null
  /** Size of the depth map (the matcher's working size). */
  width: number | null
  height: number | null
  maxFps: number | null
  /** Share of the newest map's pixels that matched the other eye (0..1); null while none is recent. */
  validFraction: number | null
}

export interface StereoStatus {
  state: StereoState
  /** The service's reason when it is not delivering; why it cannot be read otherwise. */
  error: string | null
  width: number | null
  height: number | null
  eyeWidth: number | null
  frameCount: number | null
  /** Age of the newest frame when the status was read (seconds). */
  lastFrameAgeS: number | null
  depth: StereoDepthStatus
}

export type StreamState = 'idle' | 'connecting' | 'live' | 'error'

export interface EyeBrightness {
  left: number | null
  right: number | null
}

/** What the camera shows, in order of what the operator must be told first. */
export type StereoPhase =
  | 'unreachable'
  | 'unavailable'
  | 'failed'
  | 'disabled'
  | 'stale'
  | 'depth-unavailable'
  | 'connecting'
  | 'stream-error'
  | 'dark'
  | 'live'

export const STEREO_STATUS_POLL_MS = 2000
export const STEREO_BRIGHTNESS_MS = 1000
export const STEREO_RECONNECT_MS = 3000
/** The camera service serves no frame older than this (STEREO_MAX_FRAME_AGE_S there). */
export const STEREO_STALE_S = 2
/** Mean luma (0-255) under which a frame is a dark scene. The Pi's room at night read 2.6. */
export const STEREO_DARK_LUMA = 8
export const STEREO_FPS = 10
/** The depth view is matched on the Pi's CPU; the backend holds a depth stream to this rate. */
export const STEREO_DEPTH_FPS = 5
export const STEREO_QUALITY = 70
const SAMPLE_W = 32
const SAMPLE_H = 24

const KNOWN: StereoState[] = ['active', 'failed', 'disabled', 'unconfigured']

const num = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null

function emptyDepth(): StereoDepthStatus {
  return {
    available: null,
    error: null,
    width: null,
    height: null,
    maxFps: null,
    validFraction: null,
  }
}

function empty(state: StereoState, error: string | null): StereoStatus {
  return {
    state,
    error,
    width: null,
    height: null,
    eyeWidth: null,
    frameCount: null,
    lastFrameAgeS: null,
    depth: emptyDepth(),
  }
}

function parseDepth(raw: unknown): StereoDepthStatus {
  if (!raw || typeof raw !== 'object') return emptyDepth()
  const depth = raw as Record<string, unknown>
  return {
    available: typeof depth.available === 'boolean' ? depth.available : null,
    error: typeof depth.error === 'string' && depth.error ? depth.error : null,
    width: num(depth.width),
    height: num(depth.height),
    maxFps: num(depth.max_fps),
    validFraction: num(depth.valid_fraction),
  }
}

/** GET /camera/stereo/status's body as a StereoStatus. Never throws. */
export function parseStereoStatus(payload: unknown): StereoStatus {
  const body = (payload ?? {}) as Record<string, unknown>
  if (body.status === 'unavailable') {
    return empty('unavailable', typeof body.detail === 'string' ? body.detail : null)
  }
  const data = body.data as Record<string, unknown> | null | undefined
  if (body.status === 'success' && data && typeof data === 'object') {
    const state = KNOWN.includes(data.state as StereoState) ? (data.state as StereoState) : 'unknown'
    return {
      state,
      error: typeof data.error === 'string' && data.error ? data.error : null,
      width: num(data.width),
      height: num(data.height),
      eyeWidth: num(data.eye_width),
      frameCount: num(data.frame_count),
      lastFrameAgeS: num(data.last_frame_age_s),
      depth: parseDepth(data.depth),
    }
  }
  const reason = typeof body.error === 'string' && body.error ? body.error : null
  return empty('unknown', reason ?? 'The camera status answer was not understood.')
}

/** Mean luma (0-255, Rec. 709) of RGBA pixels. */
export function meanLuma(rgba: ArrayLike<number>): number {
  const pixels = Math.floor(rgba.length / 4)
  if (pixels === 0) return 0
  let sum = 0
  for (let i = 0; i < pixels * 4; i += 4) {
    sum += 0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2]
  }
  return sum / pixels
}

/**
 * The brightness of the frame the image shows now: each eye drawn down to 32x24 on a canvas and
 * averaged (for `both` the picture's left half is the left eye). Null when the image has no frame
 * yet or the browser will not read it.
 */
export function sampleBrightness(img: HTMLImageElement, view: StereoView): EyeBrightness | null {
  const width = img.naturalWidth
  const height = img.naturalHeight
  if (!width || !height) return null
  try {
    const canvas = document.createElement('canvas')
    canvas.width = SAMPLE_W
    canvas.height = SAMPLE_H
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) return null
    const read = (sx: number, sw: number): number => {
      context.drawImage(img, sx, 0, sw, height, 0, 0, SAMPLE_W, SAMPLE_H)
      return meanLuma(context.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data)
    }
    if (view === 'both') {
      const half = Math.floor(width / 2)
      return { left: read(0, half), right: read(half, half) }
    }
    const whole = read(0, width)
    return view === 'left' ? { left: whole, right: null } : { left: null, right: whole }
  } catch {
    return null // a tainted canvas, or no 2d context
  }
}

export interface UseStereoFeedOptions {
  /** The `<img>` that shows the stream; its pixels are what the brightness is measured on. */
  image?: Ref<HTMLImageElement | null>
  /** Replaces the canvas measurement (tests). */
  sample?: (img: HTMLImageElement, view: StereoView) => EyeBrightness | null
}

export function useStereoFeed(options: UseStereoFeedOptions = {}) {
  const api = useApiService()
  const sample = options.sample ?? sampleBrightness

  // Depth is the default: it is what the stereo camera is for. The two eyes are a click away.
  const view = ref<StereoView>('depth')
  const status = reactive<StereoStatus>(empty('unknown', null))
  /** True until the first status answer: nothing is known yet, which is not a fault. */
  const statusPending = ref(true)
  const streamState = ref<StreamState>('idle')
  const brightness = reactive<EyeBrightness>({ left: null, right: null })
  const streamNonce = ref(0)
  /** performance.now() of the status read, for the age shown beside it. */
  const statusReadAt = ref<number | null>(null)
  let statusTimer: number | undefined
  let brightnessTimer: number | undefined
  let reconnectTimer: number | undefined
  let polling = false

  /** The camera is delivering: its service says active and its newest frame is recent. */
  const delivering = computed(
    () =>
      status.state === 'active' &&
      status.lastFrameAgeS !== null &&
      status.lastFrameAgeS <= STEREO_STALE_S
  )

  /** False while the page is in a hidden tab: nobody is looking, so nothing is streamed. */
  const visible = ref(typeof document === 'undefined' ? true : !document.hidden)

  /** The depth view was chosen but the camera service cannot make it (or does not say it can). */
  const depthUnavailable = computed(() => view.value === 'depth' && status.depth.available !== true)

  /** The stream is asked for only while the camera delivers, is looked at, and can make it. */
  const streamUrl = computed(() => {
    if (!delivering.value || !visible.value || depthUnavailable.value) return null
    const query = new URLSearchParams({
      eye: view.value,
      fps: String(view.value === 'depth' ? STEREO_DEPTH_FPS : STEREO_FPS),
      quality: String(STEREO_QUALITY),
      n: String(streamNonce.value),
    })
    return `/api/v2/camera/stereo/stream.mjpeg?${query.toString()}`
  })

  const dark = computed(() => {
    // The depth map's own brightness says nothing about the room: only the raw eyes can be dark.
    if (view.value === 'depth' || streamState.value !== 'live') return false
    const seen = [brightness.left, brightness.right].filter((v): v is number => v !== null)
    return seen.length > 0 && seen.every((v) => v < STEREO_DARK_LUMA)
  })

  const phase = computed<StereoPhase>(() => {
    switch (status.state) {
      case 'unreachable':
      case 'unknown':
        return 'unreachable'
      case 'unavailable':
        return 'unavailable'
      case 'failed':
        return 'failed'
      case 'disabled':
      case 'unconfigured':
        return 'disabled'
      default:
        break
    }
    if (!delivering.value) return 'stale'
    if (depthUnavailable.value) return 'depth-unavailable'
    if (streamState.value === 'error') return 'stream-error'
    if (streamState.value !== 'live') return 'connecting'
    return dark.value ? 'dark' : 'live'
  })

  function clearReconnect() {
    if (reconnectTimer !== undefined) {
      window.clearTimeout(reconnectTimer)
      reconnectTimer = undefined
    }
  }

  function reconnect() {
    clearReconnect()
    streamState.value = 'connecting'
    streamNonce.value += 1
  }

  async function refreshStatus() {
    try {
      const response = await api.get('/api/v2/camera/stereo/status')
      Object.assign(status, parseStereoStatus(response?.data))
    } catch (error) {
      const throttled = axios.isAxiosError(error) && error.response?.status === 429
      Object.assign(
        status,
        empty(
          'unreachable',
          throttled
            ? 'The camera status was throttled; asking again.'
            : 'The backend did not answer the camera status request.'
        )
      )
    }
    statusPending.value = false
    statusReadAt.value = typeof performance !== 'undefined' ? performance.now() : Date.now()
  }

  function measure() {
    const img = options.image?.value
    if (view.value === 'depth' || !img || streamState.value !== 'live') return
    const eyes = sample(img, view.value)
    if (eyes) {
      brightness.left = eyes.left
      brightness.right = eyes.right
    }
  }

  function handleStreamLoad() {
    streamState.value = 'live'
    clearReconnect()
    measure()
  }

  function handleStreamError() {
    streamState.value = 'error'
    brightness.left = brightness.right = null
    clearReconnect()
    // Asked again while the camera still delivers; until then the picture says why it is gone.
    reconnectTimer = window.setTimeout(() => {
      reconnectTimer = undefined
      if (polling && delivering.value) reconnect()
    }, STEREO_RECONNECT_MS)
  }

  function handleVisibility() {
    visible.value = !document.hidden
  }

  function start() {
    if (polling) return
    polling = true
    visible.value = !document.hidden
    document.addEventListener('visibilitychange', handleVisibility)
    void refreshStatus()
    statusTimer = window.setInterval(() => void refreshStatus(), STEREO_STATUS_POLL_MS)
    brightnessTimer = window.setInterval(measure, STEREO_BRIGHTNESS_MS)
  }

  function stop() {
    polling = false
    document.removeEventListener('visibilitychange', handleVisibility)
    window.clearInterval(statusTimer)
    window.clearInterval(brightnessTimer)
    statusTimer = brightnessTimer = undefined
    clearReconnect()
    streamState.value = 'idle'
    brightness.left = brightness.right = null
  }

  // A new stream for a new eye, or when frames return after a gap (the old stream ended).
  watch(view, () => {
    streamState.value = delivering.value ? 'connecting' : 'idle'
    brightness.left = brightness.right = null
  })
  // A hidden tab closes the stream (and the depth matching behind it); showing it again asks anew.
  watch(visible, (now) => {
    if (now) {
      if (delivering.value) reconnect()
    } else {
      clearReconnect()
      streamState.value = 'idle'
      brightness.left = brightness.right = null
    }
  })
  watch(delivering, (now) => {
    if (now) {
      reconnect()
    } else {
      clearReconnect()
      streamState.value = 'idle'
      brightness.left = brightness.right = null
    }
  })

  return {
    view,
    status,
    statusPending,
    statusReadAt,
    streamState,
    streamUrl,
    brightness,
    delivering,
    dark,
    depthUnavailable,
    phase,
    refreshStatus,
    handleStreamLoad,
    handleStreamError,
    reconnect,
    start,
    stop,
  }
}
