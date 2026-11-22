import { computed, ref } from 'vue'
import apiClient from '@/services/api'
import { failureMessage } from '@/utils/apiError'

// The mower's own aerial imagery (backend/src/api/routers/map_imagery.py):
// GET /api/v2/map/imagery and POST /api/v2/map/imagery/download. One shared
// state for every map on the page, so a finished download shows up everywhere.

export interface ImageryRegion {
  id: string
  /** [west, south, east, north] in degrees */
  bbox: [number, number, number, number]
  zoom: number
  tiles: number
  bytes: number
  downloaded_at: string
}

export interface ImageryJob {
  state: 'idle' | 'running' | 'done' | 'failed'
  blocks_total: number
  blocks_done: number
  tiles_written: number
  error: string | null
}

export interface ImageryStatus {
  source: {
    name: string
    attribution: string
    licence: string
    ground_sample_m: string
    ground_sample_note: string
    coverage: string
  }
  regions: ImageryRegion[]
  cache_bytes: number
  job: ImageryJob
  limits: { max_blocks: number; max_tiles: number; max_cache_bytes: number }
  note: string
}

export type Bbox = [number, number, number, number]

const status = ref<ImageryStatus | null>(null)
const error = ref<string | null>(null)
const loaded = ref(false)
let poll: ReturnType<typeof setInterval> | null = null

/** A box of `halfSideM` metres each way around a point. */
export function bboxAround(lat: number, lon: number, halfSideM: number): Bbox {
  const dLat = halfSideM / 111_320
  const dLon = halfSideM / (111_320 * Math.max(0.01, Math.cos((lat * Math.PI) / 180)))
  return [lon - dLon, lat - dLat, lon + dLon, lat + dLat]
}

/** The box around a ring of points, grown by `marginM` metres. null for no points. */
export function bboxOfPoints(
  points: Array<{ latitude: number; longitude: number }>,
  marginM: number
): Bbox | null {
  if (!points.length) return null
  const lats = points.map((p) => p.latitude)
  const lons = points.map((p) => p.longitude)
  const south = Math.min(...lats)
  const north = Math.max(...lats)
  const [west] = bboxAround(south, Math.min(...lons), marginM)
  const [, , east] = bboxAround(south, Math.max(...lons), marginM)
  const dLat = marginM / 111_320
  return [west, south - dLat, east, north + dLat]
}

function stopPolling() {
  if (poll) clearInterval(poll)
  poll = null
}

async function refresh(): Promise<void> {
  try {
    const body = (await apiClient.get<ImageryStatus>('/api/v2/map/imagery')).data
    if (!body || !Array.isArray(body.regions)) throw new Error('not an imagery status')
    status.value = body
    error.value = null
    if (body.job.state !== 'running') stopPolling()
  } catch (e) {
    error.value = failureMessage(e, 'Could not read the imagery status')
    stopPolling()
  } finally {
    loaded.value = true
  }
}

/** Ask the backend to download an area. Resolves to an error sentence, or null when it started. */
async function download(bbox: Bbox): Promise<string | null> {
  try {
    await apiClient.post('/api/v2/map/imagery/download', { bbox })
  } catch (e) {
    return failureMessage(e, 'Download not started')
  }
  await refresh()
  if (!poll) poll = setInterval(() => void refresh(), 3000)
  return null
}

export function useLocalImagery() {
  return {
    status,
    error,
    loaded,
    regions: computed<ImageryRegion[]>(() => status.value?.regions ?? []),
    job: computed<ImageryJob | null>(() => status.value?.job ?? null),
    refresh,
    download,
    stopPolling,
  }
}
