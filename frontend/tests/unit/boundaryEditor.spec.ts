import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { defineComponent, h } from 'vue'

// Leaflet draws on a real map; here the map only hands over its clicks.
vi.mock('@vue-leaflet/vue-leaflet', () => {
  const stub = (name: string) =>
    defineComponent({ name, inheritAttrs: false, setup: (_p, { slots }) => () => h('div', slots.default?.()) })
  return {
    LMap: defineComponent({
      name: 'LMap',
      emits: ['click'],
      setup: (_p, { slots }) => () => h('div', { 'data-testid': 'map' }, slots.default?.()),
    }),
    LTileLayer: stub('LTileLayer'),
    LMarker: stub('LMarker'),
    LPolygon: stub('LPolygon'),
    LPolyline: stub('LPolyline'),
  }
})
vi.mock('@/services/websocket', () => ({
  useWebSocket: () => ({ connect: vi.fn().mockResolvedValue(undefined), subscribe: vi.fn(), unsubscribe: vi.fn() }),
}))

import BoundaryEditor from '@/components/map/BoundaryEditor.vue'
import apiService from '@/services/api'
import { useMapStore } from '@/stores/map'

const api = apiService as unknown as Record<'get' | 'put', ReturnType<typeof vi.fn>>
type Corner = [number, number]
// (east, north) in units of about 1.1 m north and 0.85 m east.
const at = ([e, n]: Corner) => ({ lat: 40 + n * 1e-5, lng: -75 + e * 1e-5 })
const polygon = (corners: Corner[]) =>
  corners.map((c) => ({ latitude: at(c).lat, longitude: at(c).lng }))
const YARD: Corner[] = [[0, 0], [40, 0], [40, 40], [0, 40]]
const L_YARD: Corner[] = [[0, 0], [40, 0], [40, 20], [20, 20], [20, 40], [0, 40]]

let wrapper: VueWrapper | null = null
let saved: any

async function open(yard: Corner[], mode: 'exclusion' | 'mowing') {
  const ring = yard.map((c) => [at(c).lng, at(c).lat])
  saved = {
    provider: 'osm',
    updated_at: 'v1',
    markers: [],
    zones: [
      {
        zone_id: 'yard',
        zone_type: 'boundary',
        name: 'Yard',
        geometry: { type: 'Polygon', coordinates: [[...ring, ring[0]]] },
      },
    ],
  }
  api.get.mockImplementation(async () => ({ data: saved }))
  api.put.mockImplementation(async (_url: string, body: any) => {
    saved = { ...body, updated_at: 'v2' }
    return { data: { status: 'accepted', updated_at: 'v2' } }
  })
  const pinia = createPinia()
  setActivePinia(pinia)
  wrapper = mount(BoundaryEditor, { global: { plugins: [pinia] } })
  await flushPromises()
  useMapStore().setEditMode(mode)
  await flushPromises()
}

async function draw(corners: Corner[]) {
  for (const c of corners) wrapper!.getComponent({ name: 'LMap' }).vm.$emit('click', { latlng: at(c) })
  await flushPromises()
}

async function save() {
  await wrapper!.findAll('button').find((b) => b.text().includes('Save'))!.trigger('click')
  await flushPromises()
}

beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
})
afterEach(() => {
  wrapper?.unmount()
  wrapper = null
})

describe('BoundaryEditor', () => {
  it('saves an exclusion zone drawn inside the boundary', async () => {
    await open(YARD, 'exclusion')
    await draw([[10, 10], [15, 10], [15, 15]])
    await save()
    expect(saved.zones.map((z: any) => z.zone_type)).toEqual(['boundary', 'exclusion'])
    expect(wrapper!.text()).toContain('Changes saved successfully')
  })

  it('shows why the mower refused a zone, and keeps the drawing to be corrected', async () => {
    await open(YARD, 'exclusion')
    const reason = "Exclusion zone 'Exclusion Zone' is not completely inside the mowing boundary."
    api.put.mockRejectedValueOnce({ response: { status: 400, data: { detail: reason } } })
    await draw([[38, 10], [45, 10], [45, 15]])
    await save()
    expect(wrapper!.get('.alert-danger').text()).toContain(reason)
    expect(useMapStore().configuration?.exclusion_zones).toEqual([])

    await save() // the corners are still there: a second try sends one zone, not two
    expect(saved.zones.filter((z: any) => z.zone_type === 'exclusion')).toHaveLength(1)
  })

  it('sends a mowing zone in the arm of an L-shaped lawn as it was drawn', async () => {
    await open(L_YARD, 'mowing')
    const arm: Corner[] = [[2, 22], [18, 22], [18, 38], [2, 38]]
    await draw(arm)
    await save()
    const sent = saved.zones.find((z: any) => z.zone_type === 'mow').geometry.coordinates[0]
    expect(sent.slice(0, 4)).toEqual(polygon(arm).map((p) => [p.longitude, p.latitude]))
  })

  it('clips a mowing zone that reaches over the edge of a plain lawn', async () => {
    await open(YARD, 'mowing')
    await draw([[30, 10], [40.5, 10], [40.5, 20], [30, 20]])
    await save()
    const sent = saved.zones.find((z: any) => z.zone_type === 'mow').geometry.coordinates[0]
    const east = Math.max(...sent.map((p: number[]) => p[0]))
    expect(east).toBeCloseTo(at([40, 0]).lng, 9)
  })
})
