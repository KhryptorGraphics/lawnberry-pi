export type TileLayerOverlay = {
  url: string
  attribution?: string
  subdomains?: string | string[]
  minZoom?: number
  maxZoom?: number
  /** Leaflet scales tiles of this zoom for every zoom outside it. */
  nativeZoom?: number
  /** true: tiles this mower holds on disk, only inside the downloaded regions. */
  local?: boolean
}

export type TileLayerConfig = {
  url: string
  attribution: string
  subdomains?: string | string[]
  maxZoom?: number
  /** The deepest zoom the source has; Leaflet enlarges it beyond that. */
  maxNativeZoom?: number
  overlay?: TileLayerOverlay
}


// Owner decision 2026-11-22: every map source is free and open, and the maps
// open on aerial imagery. Sources:
// - USGS The National Map orthoimagery tiles: public domain, fast, to zoom 16
//   (about 2 m per pixel), so the whole country is there without a download.
// - USDA NAIP at 0.3 to 0.6 m: public domain, but the USGS service takes 10 to
//   40 s per picture, so the backend downloads an area once
//   (POST /api/v2/map/imagery/download) and the frontend server serves the
//   tiles from the mower's own disk under /map-tiles.
// - OpenStreetMap and OpenTopoMap (ODbL data) for the street and terrain styles.
// Google Maps and Esri World Imagery are proprietary and are not loaded.
const USGS = 'https://basemap.nationalmap.gov/arcgis/rest/services'
const USGS_ATTRIBUTION = 'USGS The National Map: Orthoimagery (public domain)'
export const MAX_MAP_ZOOM = 22
export const USGS_NATIVE_ZOOM = 16

/** The mower's own high-resolution tiles; shown only inside downloaded regions. */
export const LOCAL_AERIAL_LAYER: TileLayerOverlay = {
  url: '/map-tiles/naip/{z}/{x}/{y}.jpg',
  attribution: 'USDA NAIP (public domain)',
  minZoom: USGS_NATIVE_ZOOM + 1,
  maxZoom: MAX_MAP_ZOOM,
  nativeZoom: 19,
  local: true,
}

const OSM_TILE_LAYERS: Record<string, TileLayerConfig> = {
  standard: {
    url: 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
    attribution: '© OpenStreetMap contributors',
    subdomains: ['a', 'b', 'c'],
    maxZoom: MAX_MAP_ZOOM,
    maxNativeZoom: 19,
  },
  satellite: {
    url: `${USGS}/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}`,
    attribution: USGS_ATTRIBUTION,
    maxZoom: MAX_MAP_ZOOM,
    maxNativeZoom: USGS_NATIVE_ZOOM,
    overlay: LOCAL_AERIAL_LAYER,
  },
  // Aerial with the USGS's own labels and contours up to zoom 16.
  hybrid: {
    url: `${USGS}/USGSImageryTopo/MapServer/tile/{z}/{y}/{x}`,
    attribution: USGS_ATTRIBUTION,
    maxZoom: MAX_MAP_ZOOM,
    maxNativeZoom: USGS_NATIVE_ZOOM,
    overlay: LOCAL_AERIAL_LAYER,
  },
  terrain: {
    url: 'https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',
    attribution: 'Map data © OpenStreetMap contributors, SRTM | Map style © OpenTopoMap (CC-BY-SA)',
    subdomains: ['a', 'b', 'c'],
    maxZoom: MAX_MAP_ZOOM,
    maxNativeZoom: 17,
  },
}

export function getOsmTileLayer(style: string | null | undefined): TileLayerConfig {
  // Aerial is the default: a picture of the ground, not a road map.
  const key = (style || 'satellite').toLowerCase().trim()
  return OSM_TILE_LAYERS[key] || OSM_TILE_LAYERS.satellite
}
