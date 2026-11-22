import { describe, it, expect } from 'vitest'
import { getOsmTileLayer, isSecureMapsContext, shouldUseGoogleProvider } from '@/utils/mapProviders'

describe('map provider helpers', () => {
  describe('isSecureMapsContext', () => {
    const secureCases: Array<[string, string]> = [
      ['https:', 'example.com'],
      ['http:', 'localhost'],
      ['http:', '127.0.0.1'],
      ['http:', '::1'],
      ['http:', '192.168.1.23'],
      ['http:', '10.0.0.5'],
      ['http:', '172.20.4.18'],
      ['http:', 'lawnberry.local'],
      ['http:', 'mower.lan'],
      ['http:', 'garden.home'],
      ['http:', 'robot.internal'],
      ['http:', 'mower']
    ]

    secureCases.forEach(([protocol, hostname]) => {
      it(`allows protocol=${protocol} hostname=${hostname}`, () => {
        expect(isSecureMapsContext({ protocol, hostname })).toBe(true)
      })
    })

    const insecureCases: Array<[string, string]> = [
      ['http:', 'example.com'],
      ['ftp:', 'garden.example'],
      ['ws:', 'maps.example.org'],
      ['http:', '203.0.113.10']
    ]

    insecureCases.forEach(([protocol, hostname]) => {
      it(`blocks protocol=${protocol} hostname=${hostname}`, () => {
        expect(isSecureMapsContext({ protocol, hostname })).toBe(false)
      })
    })
  })

  describe('shouldUseGoogleProvider', () => {
    it('is never true: map sources are free and open by owner decision', () => {
      expect(shouldUseGoogleProvider('osm', 'abc', { protocol: 'https:', hostname: 'example.com' })).toBe(false)
      expect(shouldUseGoogleProvider('google', 'key', { protocol: 'https:', hostname: 'example.com' })).toBe(false)
      expect(shouldUseGoogleProvider('google', 'key', { protocol: 'http:', hostname: '192.168.1.5' })).toBe(false)
    })
  })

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
