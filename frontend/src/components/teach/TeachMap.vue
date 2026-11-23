<template>
  <figure class="teach-map" data-testid="teach-map">
    <LMap
      ref="mapRef"
      :zoom="zoom"
      :center="center"
      :use-global-leaflet="false"
      :options="{ zoomControl: true, attributionControl: true }"
      style="height: 100%; width: 100%"
      @ready="onReady"
    >
      <LTileLayer
        :url="tiles.url"
        :attribution="tiles.attribution"
        :subdomains="tiles.subdomains"
        :max-zoom="tiles.maxZoom"
        :options="{ maxNativeZoom: tiles.maxNativeZoom }"
      />
      <LocalAerialTiles v-if="tiles.overlay?.local" :layer="tiles.overlay" />

      <!-- What is already on the map, for reference only. -->
      <LPolygon v-if="boundary.length > 2" :lat-lngs="boundary" class-name="teach-existing" :interactive="false" :fill="false" :weight="2" />
      <LPolygon
        v-for="(ring, i) in exclusions"
        :key="`ex-${i}`"
        :lat-lngs="ring"
        class-name="teach-existing teach-existing--exclusion"
        :interactive="false"
        :weight="2"
      />

      <!-- The live trace: every stored point; float stretches are drawn over it, dashed. -->
      <LPolyline v-if="traceLine.length > 1" :lat-lngs="traceLine" class-name="teach-trace" :interactive="false" :weight="4" />
      <LPolyline
        v-for="(run, i) in floatRuns"
        :key="`float-${i}-${run.length}`"
        :lat-lngs="run"
        class-name="teach-float"
        :interactive="false"
        :weight="6"
        :dash-array="'2 9'"
      />

      <!-- The reviewed shape, after simplification. -->
      <template v-if="reviewLine.length > 1">
        <LPolygon v-if="closed" :lat-lngs="reviewLine" class-name="teach-review" :interactive="false" :weight="3" />
        <LPolyline v-else :lat-lngs="reviewLine" class-name="teach-review" :interactive="false" :weight="3" />
      </template>
      <LPolyline
        v-if="closingSegment"
        :lat-lngs="closingSegment"
        class-name="teach-closing"
        :interactive="false"
        :weight="3"
        :dash-array="'6 8'"
      />
      <LCircleMarker
        v-for="(p, i) in problemPoints"
        :key="`problem-${i}`"
        :lat-lng="p"
        :radius="11"
        class-name="teach-problem"
        :interactive="false"
        :weight="3"
      />
      <LCircleMarker v-if="here" :lat-lng="here" :radius="7" class-name="teach-here" :interactive="false" :weight="2" />
    </LMap>
    <ul class="teach-map__legend" aria-hidden="true">
      <li><span class="swatch swatch--trace" />RTK fixed</li>
      <li v-if="floatRuns.length"><span class="swatch swatch--float" />RTK float</li>
      <li v-if="reviewLine.length > 1"><span class="swatch swatch--review" />Simplified</li>
      <li v-if="boundary.length > 2"><span class="swatch swatch--existing" />On the map now</li>
    </ul>
    <figcaption class="sr-only">{{ caption }}</figcaption>
  </figure>
</template>

<script setup lang="ts">
// The teach map: aerial imagery, the zones already saved, the live trace and the reviewed
// shape. Display only: no layer takes a click, nothing here edits the map or sends a command.
import { computed, nextTick, ref, watch } from 'vue'
import { LCircleMarker, LMap, LPolygon, LPolyline, LTileLayer } from '@vue-leaflet/vue-leaflet'
import type L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import LocalAerialTiles from '@/components/map/LocalAerialTiles.vue'
import { useMapStore } from '@/stores/map'
import { getOsmTileLayer } from '@/utils/mapProviders'
import type { TeachTrackPoint } from '@/types/teach'

type LatLng = [number, number]

const props = withDefaults(
  defineProps<{
    track: TeachTrackPoint[]
    /** Simplified geometry under review; empty while recording. */
    reviewGeometry?: LatLng[]
    /** true for a boundary or exclusion (drawn as a ring). */
    closed?: boolean
    closingSegment?: [LatLng, LatLng] | null
    problemPoints?: LatLng[]
    /** Keep the newest point in view while recording. */
    follow?: boolean
  }>(),
  { reviewGeometry: () => [], closed: false, closingSegment: null, problemPoints: () => [], follow: true }
)

const mapStore = useMapStore()
const mapRef = ref<{ leafletObject?: L.Map } | null>(null)
const tiles = getOsmTileLayer('satellite')
const zoom = ref(19)

const ring = (zone: { polygon?: Array<{ latitude: number; longitude: number }> } | null | undefined): LatLng[] =>
  (zone?.polygon ?? []).map((p) => [p.latitude, p.longitude])
const boundary = computed(() => ring(mapStore.configuration?.boundary_zone))
const exclusions = computed(() => (mapStore.configuration?.exclusion_zones ?? []).map(ring).filter((r) => r.length > 2))

const traceLine = computed<LatLng[]>(() => props.track.map(([lat, lon]) => [lat, lon]))
/** Runs of consecutive float points, each joined to the point before it so no stretch is a lone dot. */
const floatRuns = computed<LatLng[][]>(() => {
  const runs: LatLng[][] = []
  let run: LatLng[] = []
  props.track.forEach(([lat, lon, q], i) => {
    if (q === 'float') {
      if (!run.length && i > 0) run.push([props.track[i - 1][0], props.track[i - 1][1]])
      run.push([lat, lon])
    } else if (run.length) {
      runs.push(run)
      run = []
    }
  })
  if (run.length) runs.push(run)
  return runs
})
const reviewLine = computed<LatLng[]>(() => props.reviewGeometry)
const here = computed<LatLng | null>(() => (traceLine.value.length ? traceLine.value[traceLine.value.length - 1] : null))

const center = ref<LatLng>(initialCenter())
function initialCenter(): LatLng {
  if (props.track.length) return [props.track[0][0], props.track[0][1]]
  if (boundary.value.length) return boundary.value[0]
  const c = mapStore.configuration?.center_point
  return c ? [c.latitude, c.longitude] : [37.7749, -122.4194]
}

function fit(points: LatLng[]) {
  const map = mapRef.value?.leafletObject
  if (!map || !points.length) return
  if (points.length === 1) map.setView(points[0], Math.max(map.getZoom(), 19), { animate: false })
  else map.fitBounds(points as L.LatLngBoundsExpression, { padding: [24, 24], maxZoom: 21, animate: false })
}
function onReady() {
  void nextTick(() => fit(traceLine.value.length ? traceLine.value : boundary.value))
}

// While recording, keep the newest point on screen without re-fitting on every point.
watch(here, (p) => {
  const map = mapRef.value?.leafletObject
  if (!p || !map || !props.follow) return
  if (!map.getBounds().pad(-0.15).contains(p)) map.panTo(p, { animate: false })
})
// A new recording, or the first read of an existing one: frame it.
watch(
  () => props.track.length > 0,
  (has) => has && fit(traceLine.value)
)
watch(reviewLine, (line, before) => {
  if (line.length && !before?.length) fit(line)
})
watch(boundary, (b) => {
  if (b.length && !props.track.length) fit(b)
})

/** Bring a place (a problem the review names) into view. */
function focus(point: LatLng) {
  mapRef.value?.leafletObject?.setView(point, 21, { animate: false })
}
defineExpose({ focus })

const caption = computed(() => {
  const n = props.track.length
  const floats = props.track.filter((p) => p[2] === 'float').length
  const parts = [n ? `Map of the recorded trace: ${n} points` : 'Map: no points recorded yet']
  if (floats) parts.push(`${floats} of them RTK float`)
  if (reviewLine.value.length) parts.push(`simplified to ${reviewLine.value.length} points`)
  if (props.problemPoints.length) parts.push(`${props.problemPoints.length} problem location marked`)
  return `${parts.join(', ')}.`
})
</script>

<style scoped>
.teach-map {
  position: relative;
  height: clamp(240px, 46vh, 520px);
  margin: 0;
  border: 2px solid var(--signal-cyan);
  border-radius: var(--radius-md);
  overflow: hidden;
  /* Leaflet's panes use z-indexes up to 1000: keep them inside this box, under the nav and the dock. */
  isolation: isolate;
  background: var(--surface-1);
}
/* Colours are tokens (so Sunlight keeps them), each with its own stroke pattern or shape. */
.teach-map :deep(.teach-existing) {
  stroke: var(--text);
  stroke-dasharray: 2 6;
  fill: none;
}
.teach-map :deep(.teach-existing--exclusion) {
  stroke: var(--status-fault-text);
  fill: var(--status-fault);
  fill-opacity: 0.12;
}
.teach-map :deep(.teach-trace) {
  stroke: var(--status-ok);
  fill: none;
}
.teach-map :deep(.teach-float) {
  stroke: var(--status-warn);
  stroke-linecap: round;
  fill: none;
}
.teach-map :deep(.teach-review) {
  stroke: var(--signal-cyan);
  fill: var(--signal-cyan);
  fill-opacity: 0.14;
}
.teach-map :deep(.teach-closing) {
  stroke: var(--text);
  fill: none;
}
.teach-map :deep(.teach-problem) {
  stroke: var(--status-fault);
  fill: var(--status-fault);
  fill-opacity: 0.25;
}
.teach-map :deep(.teach-here) {
  stroke: var(--surface-0);
  fill: var(--text);
  fill-opacity: 1;
}
.teach-map__legend {
  position: absolute;
  left: var(--space-sm);
  bottom: var(--space-sm);
  z-index: 800;
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-xs) var(--space-md);
  max-width: calc(100% - 2 * var(--space-sm));
  margin: 0;
  padding: var(--space-xs) var(--space-sm);
  list-style: none;
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  background: var(--surface-0);
  color: var(--text);
  font-size: var(--text-small);
  pointer-events: none;
}
.teach-map__legend li {
  display: inline-flex;
  align-items: center;
  gap: var(--space-xs);
}
.swatch {
  display: inline-block;
  width: 22px;
  border-top: 4px solid var(--tone-line);
}
.swatch--trace { --tone-line: var(--status-ok); }
.swatch--float { --tone-line: var(--status-warn); border-top-style: dotted; }
.swatch--review { --tone-line: var(--signal-cyan); }
.swatch--existing { --tone-line: var(--text); border-top-style: dashed; border-top-width: 2px; }
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
</style>
