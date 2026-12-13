// The rules of backend/src/api/routers/camera.py's /camera/stereo/* routes for the Playwright
// mock: the camera service's status envelope (or `unavailable` when its socket is absent), a
// frame answered only while the camera is active with a frame younger than 2 s (otherwise 503 with
// {status: "error", reason}), 400 for a bad eye or quality, and a stream that is refused the same
// way. The picture is a PNG, not a JPEG, with each eye one flat colour so a spec can know the
// brightness the page should measure: the router relays real JPEGs, the page does not care.
// `eye=depth` is the camera service's colourised disparity map (a PNG of two flat "depth" colours
// here); the status carries its `depth` block, which a spec can switch off.
import { deflateSync } from 'node:zlib'
import type { HttpMethod } from './mock-backend'

export type Rgb = [number, number, number]

/** The `depth` block of the camera service's stereo status. */
export interface StereoDepthState {
  available: boolean
  error: string | null
  /** Share of the newest map that matched, 0..1; null while none is recent. */
  valid_fraction: number | null
}

export interface StereoCameraState {
  /** The camera service's state: active | failed | disabled; `unavailable` is its socket absent. */
  state: 'active' | 'failed' | 'disabled' | 'unavailable'
  error: string | null
  width: number | null
  height: number | null
  eye_width: number | null
  frame_count: number
  last_frame_age_s: number | null
  left: Rgb
  right: Rgb
  /** What the camera service says of the depth view; null: it reports none (an older service). */
  depth: StereoDepthState | null
}

export interface StereoAnswer {
  status: number
  headers: Record<string, string>
  body: Buffer | string
}

const MAX_FRAME_AGE_S = 2
const UNAVAILABLE = 'The camera service is not running or cannot be reached.'

const CRC = (() => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    table[n] = c >>> 0
  }
  return table
})()

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff
  for (const b of bytes) c = CRC[(c ^ b) & 0xff] ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

function chunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.alloc(12 + data.length)
  out.writeUInt32BE(data.length, 0)
  out.write(type, 4, 'ascii')
  Buffer.from(data).copy(out, 8)
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length)
  return out
}

/** A PNG of `width` x `height` whose left half is `left` and right half `right` (RGB). */
export function twoTonePng(width: number, height: number, left: Rgb, right: Rgb): Buffer {
  const row = Buffer.alloc(1 + width * 3)
  for (let x = 0; x < width; x++) {
    const colour = x < width / 2 ? left : right
    row[1 + x * 3] = colour[0]
    row[2 + x * 3] = colour[1]
    row[3 + x * 3] = colour[2]
  }
  const raw = Buffer.concat(Array.from({ length: height }, () => row))
  const header = Buffer.alloc(13)
  header.writeUInt32BE(width, 0)
  header.writeUInt32BE(height, 4)
  header[8] = 8 // bit depth
  header[9] = 2 // truecolour
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ])
}

export class MockStereo {
  /** What the camera service reports; a spec changes it. The default is a healthy, lit scene. */
  public camera: StereoCameraState = {
    state: 'active',
    error: null,
    width: 2560,
    height: 960,
    eye_width: 1280,
    frame_count: 1200,
    last_frame_age_s: 0.04,
    left: [120, 120, 120],
    right: [40, 40, 40],
    depth: { available: true, error: null, valid_fraction: 0.41 },
  }

  /** Stereo requests the page made, as `GET /path?query`. */
  public readonly requests: string[] = []

  /** Replace what the camera reports, e.g. `{ state: 'failed', error: '...' }`. */
  set(change: Partial<StereoCameraState>) {
    this.camera = { ...this.camera, ...change }
  }

  /** A dark room: both eyes nearly black. */
  dark() {
    this.set({ left: [3, 3, 3], right: [3, 3, 3] })
  }

  /** A camera service that cannot make the depth view, with its reason (or one that predates it). */
  noDepth(error: string | null = 'OpenCV is not available to compute depth') {
    this.set({ depth: error === null ? null : { available: false, error, valid_fraction: null } })
  }

  private refusal(): string | null {
    const c = this.camera
    if (c.state === 'unavailable') return UNAVAILABLE
    if (c.state !== 'active') return c.error ?? `stereo camera ${c.state}`
    if (c.last_frame_age_s === null) return `No stereo frame yet (${c.error ?? 'none delivered'})`
    if (c.last_frame_age_s > MAX_FRAME_AGE_S) {
      return `The newest stereo frame is ${c.last_frame_age_s.toFixed(1)} s old (stereo camera active)`
    }
    return null
  }

  private json(status: number, payload: unknown): StereoAnswer {
    return {
      status,
      headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
      body: JSON.stringify(payload),
    }
  }

  /** The answer to a /api/v2/camera/stereo/* request; null for any other path. */
  answer(method: HttpMethod, pathname: string, query: URLSearchParams): StereoAnswer | null {
    if (method !== 'GET' || !pathname.startsWith('/api/v2/camera/stereo/')) return null
    this.requests.push(`${method} ${pathname}?${query.toString()}`)
    const c = this.camera

    if (pathname === '/api/v2/camera/stereo/status') {
      if (c.state === 'unavailable') {
        return this.json(200, { status: 'unavailable', available: false, detail: UNAVAILABLE })
      }
      return this.json(200, {
        status: 'success',
        data: {
          state: c.state,
          error: c.error,
          device_path: '/dev/v4l/by-id/usb-ELP-stereo-video-index0',
          frame_count: c.frame_count,
          width: c.width,
          height: c.height,
          eye_width: c.eye_width,
          last_frame_age_s: c.last_frame_age_s,
          ...(c.depth === null
            ? {}
            : {
                depth: {
                  ...c.depth,
                  max_fps: 5,
                  width: 480,
                  height: 360,
                  num_disparities: 48,
                  rectified: false,
                },
              }),
        },
      })
    }

    const stream = pathname === '/api/v2/camera/stereo/stream.mjpeg'
    if (stream || pathname === '/api/v2/camera/stereo/frame') {
      const eye = query.get('eye') ?? 'left'
      const eyes = stream ? ['left', 'right', 'both', 'depth'] : ['left', 'right', 'depth']
      if (!eyes.includes(eye)) {
        return this.json(400, { status: 'error', reason: `eye must be one of ${eyes.join(', ')}` })
      }
      const quality = query.get('quality')
      if (quality !== null && !(/^\d+$/.test(quality) && +quality >= 10 && +quality <= 95)) {
        return this.json(400, {
          status: 'error',
          reason: 'quality must be an integer from 10 to 95',
        })
      }
      const refused = this.refusal()
      if (refused) return this.json(503, { status: 'error', reason: refused })
      if (eye === 'depth' && c.depth?.available !== true) {
        return this.json(503, {
          status: 'error',
          reason: c.depth?.error ?? 'Unknown command: get_stereo_depth',
        })
      }
      const png =
        eye === 'depth'
          ? twoTonePng(48, 36, [30, 214, 178], [214, 40, 28]) // far (cool) beside near (warm)
          : eye === 'both'
            ? twoTonePng(64, 24, c.left, c.right)
            : twoTonePng(
                64,
                48,
                eye === 'left' ? c.left : c.right,
                eye === 'left' ? c.left : c.right
              )
      return {
        status: 200,
        headers: {
          'content-type': 'image/png',
          'cache-control': 'no-store',
          'x-frame-age-s': String(c.last_frame_age_s),
          'x-frame-id': `stereo_${c.frame_count}`,
        },
        body: png,
      }
    }
    return this.json(404, { detail: 'Not Found' })
  }
}
