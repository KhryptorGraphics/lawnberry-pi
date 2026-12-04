import { describe, it, expect } from 'vitest'
import { getOsmTileLayer } from '@/utils/mapProviders'

describe('map provider helpers', () => {
  describe('getOsmTileLayer', () => {
    it('returns public-domain aerial imagery by default, not a road map', () => {
      for (const style of [undefined, null, '', 'unknown-style', 'satellite']) {
        const config = getOsmTileLayer(style)
        expect(config.url).toContain('basemap.nationalmap.gov')
        expect(config.url).toContain('USGSImageryOnly')
        expect(config.attribution.toLowerCase()).toContain('public domain')
      }
    })

    it('enlarges the USGS tiles beyond their deepest zoom instead of going blank', () => {
      const config = getOsmTileLayer('satellite')
      expect(config.maxNativeZoom).toBe(16)
      expect(config.maxZoom).toBe(22)
    })

    it('lays the locally hosted NAIP tiles over the aerial styles from zoom 17', () => {
      for (const style of ['satellite', 'hybrid']) {
        const overlay = getOsmTileLayer(style).overlay
        expect(overlay?.url).toBe('/map-tiles/naip/{z}/{x}/{y}.jpg')
        expect(overlay?.local).toBe(true)
        expect(overlay?.minZoom).toBe(17)
        expect(overlay?.nativeZoom).toBe(19)
      }
      expect(getOsmTileLayer('standard').overlay).toBeUndefined()
    })

    it('loads no proprietary source in any style', () => {
      for (const style of ['standard', 'satellite', 'hybrid', 'terrain']) {
        const config = getOsmTileLayer(style)
        const urls = [config.url, config.overlay?.url ?? ''].join(' ')
        expect(urls).not.toMatch(/google|arcgisonline|esri|mapbox|bing/i)
      }
    })

    it('still offers the street map and normalizes style casing', () => {
      expect(getOsmTileLayer('standard').url).toContain('tile.openstreetmap.org')
      expect(getOsmTileLayer('TERRAIN').url).toContain('opentopomap')
    })
  })
})
