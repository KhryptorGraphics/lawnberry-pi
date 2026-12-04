<template>
  <div class="mission-map-editor" :class="{ 'cursor-crosshair': isDrawing }">
    <LMap
      ref="mapRef"
      :zoom="zoom"
      :center="center"
      :use-global-leaflet="false"
      style="height: 100%; width: 100%"
      @ready="onMapReady"
      @click="onMapClick"
    >
      <LTileLayer
        v-if="tileLayerConfig"
        :key="tileLayerKey"
        :url="tileLayerConfig.url"
        :attribution="tileLayerConfig.attribution"
        :subdomains="tileLayerConfig.subdomains"
        :max-zoom="tileLayerConfig.maxZoom"
        :options="{ maxNativeZoom: tileLayerConfig.maxNativeZoom }"
      />
      <LocalAerialTiles
        v-if="tileLayerConfig?.overlay?.local"
        :key="`overlay-${tileLayerKey}`"
        :layer="tileLayerConfig.overlay"
      />
      <LLayerGroup ref="overlayGroupRef">
        <!-- Waypoints and Path -->
        <LPolyline :lat-lngs="waypointLatLngs" :color="'#00ffff'" :weight="3" />
        <LMarker
          v-for="(wp, idx) in waypoints"
          :key="`wp-${wp.id}`"
          :lat-lng="[wp.lat, wp.lon]"
          :draggable="true"
          :icon="waypointIcon(idx + 1)"
          @dragend="(e) => onWaypointDragEnd(wp, e)"
          @contextmenu="() => onWaypointContextMenu(wp)"
        />

        <!-- Coverage plan preview (the Maps page's panel): drawn only, never clickable, so a
             click on it still adds a waypoint. Its colour is a token (see the style below). -->
        <LPolyline
          v-if="plannedPath.length > 1"
          :lat-lngs="plannedPath"
          class-name="planned-path"
          :weight="3"
          :opacity="0.9"
          :dash-array="'6 8'"
          :interactive="false"
        />

        <!-- Mower Position -->
        <LCircleMarker
          v-if="mowerLatLng"
          :lat-lng="mowerLatLng"
          :radius="6"
          :color="'#32cd32'"
          :weight="2"
          :fill-opacity="0.9"
        />
        <LCircle
          v-if="mowerLatLng && accuracyRadius > 0"
          :lat-lng="mowerLatLng"
          :radius="accuracyRadius"
          :color="'#3399ff'"
          :weight="1"
          :fill-opacity="0.15"
        />
      </LLayerGroup>
    </LMap>
    <div v-if="providerBadge" class="provider-badge">{{ providerBadge }}</div>
    <div v-if="plannedPath.length > 1" class="plan-legend" data-testid="mission-plan-legend">
      <span class="plan-legend__line" aria-hidden="true" />Planned path (preview only)
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted, watch, computed } from 'vue';
import {
  LMap,
  LTileLayer,
  LLayerGroup,
  LMarker,
  LPolyline,
  LCircleMarker,
  LCircle,
} from '@vue-leaflet/vue-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

import LocalAerialTiles from '@/components/map/LocalAerialTiles.vue';
import { useMapStore } from '@/stores/map';
import { getOsmTileLayer } from '@/utils/mapProviders';
import type { TileLayerConfig } from '@/utils/mapProviders';
import type { Waypoint } from '@/stores/mission';

// Props
const props = withDefaults(
  defineProps<{
    waypoints: Waypoint[];
    mowerPosition: { lat: number; lon: number; accuracy: number } | null;
    followMower: boolean;
    /** A coverage-plan preview's path as [lat, lon]; read-only, empty when there is none. */
    plannedPath?: Array<[number, number]>;
  }>(),
  { plannedPath: () => [] }
);

// Emits
const emit = defineEmits<{
  (e: 'add-waypoint', lat: number, lon: number): void;
  (e: 'update-waypoint', waypoint: Waypoint): void;
  (e: 'remove-waypoint', id: string): void;
}>();

// Component State
const mapStore = useMapStore();
const mapRef = ref<any>(null);
let map: L.Map | null = null;
const overlayGroupRef = ref<any>(null);

const zoom = ref(18);
const center = ref<[number, number]>([37.7749, -122.4194]);
const isDrawing = ref(true); // Or some other logic to control cursor

// Map Layers State
const tileLayerConfig = ref<TileLayerConfig | null>(null);
const tileLayerKey = ref(0);
const providerBadge = ref('');

// Computed properties for rendering
const waypointLatLngs = computed(() => props.waypoints.map((wp): [number, number] => [wp.lat, wp.lon]));
const mowerLatLng = computed<[number, number] | null>(() => (props.mowerPosition ? [props.mowerPosition.lat, props.mowerPosition.lon] : null));
const accuracyRadius = computed(() => props.mowerPosition?.accuracy || 0);

function waypointIcon(index: number): L.Icon<L.IconOptions> {
  // @vue-leaflet/vue-leaflet's <l-marker :icon> prop is typed as L.Icon<L.IconOptions>
  // only, but Leaflet's real Marker.options.icon accepts Icon | DivIcon at runtime.
  return L.divIcon({
    html: `<div class='wp-pin'><span>${index}</span></div>`,
    className: 'wp-pin-wrap',
    iconSize: [24, 24],
    iconAnchor: [12, 12],
  }) as unknown as L.Icon<L.IconOptions>;
}

// --- Lifecycle ---
onMounted(async () => {
  // Set initial center
  const configCenter = mapStore.configuration?.center_point;
  if (configCenter) {
    center.value = [configCenter.latitude, configCenter.longitude];
    zoom.value = mapStore.configuration?.zoom_level || 18;
  }
});

onUnmounted(() => {
  map = null;
});

// --- Map Readiness and Initialization ---
async function onMapReady() {
  if (!mapRef.value) return;
  map = mapRef.value.leafletObject;
  await initializeBaseLayer();
}

async function initializeBaseLayer() {
  if (!map) return;

  // Free and open sources only (utils/mapProviders.ts); the saved style picks between them.
  const style = await loadMapStyle();
  providerBadge.value = style === 'standard' ? 'OpenStreetMap' : style === 'terrain' ? 'OpenTopoMap' : 'USGS / NAIP aerial';
  tileLayerConfig.value = getOsmTileLayer(style);
  tileLayerKey.value++;
}

type MapStyle = 'standard' | 'satellite' | 'hybrid' | 'terrain';

// The map style from the backend (same contract as MapsView). No key is read: none is used.
async function loadMapStyle(): Promise<MapStyle> {
  try {
    const res = await fetch('/api/v2/settings/maps', { headers: { 'Cache-Control': 'no-cache' } });
    if (res && res.ok) {
      const data = await res.json();
      if (['standard', 'satellite', 'hybrid', 'terrain'].includes(String(data?.style))) return data.style;
    }
  } catch (e) {
    console.warn('Failed to load /api/v2/settings/maps; defaulting to open aerial imagery', e);
  }
  return 'satellite';
}

// --- Event Handlers ---
function onMapClick(e: L.LeafletMouseEvent) {
  emit('add-waypoint', e.latlng.lat, e.latlng.lng);
}

function onWaypointDragEnd(waypoint: Waypoint, event: any) {
  const newPosition = event.target.getLatLng();
  emit('update-waypoint', { ...waypoint, lat: newPosition.lat, lon: newPosition.lng });
}

function onWaypointContextMenu(waypoint: Waypoint) {
  emit('remove-waypoint', waypoint.id);
}

// --- Watchers ---
watch(() => props.followMower, (isFollowing) => {
  if (isFollowing && mowerLatLng.value) {
    center.value = [mowerLatLng.value[0], mowerLatLng.value[1]];
  }
});

watch(mowerLatLng, (newPosition) => {
  if (props.followMower && newPosition) {
    center.value = [newPosition[0], newPosition[1]];
  }
});

// --- Public API ---
function recenter(lat: number, lon: number, z?: number) {
  center.value = [lat, lon];
  if (z) {
    zoom.value = z;
  }
}

defineExpose({ recenter });
</script>

<style scoped>
.mission-map-editor {
  width: 100%;
  height: 100%;
  position: relative;
}
.cursor-crosshair {
  cursor: crosshair;
}
.provider-badge {
  position: absolute;
  bottom: 5px;
  right: 5px;
  background: rgba(255, 255, 255, 0.7);
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 0.8rem;
  z-index: 401; /* Above leaflet but below controls */
}
</style>

<style>
/* Global styles for waypoint markers */
.wp-pin-wrap {
  background: transparent;
  border: none;
}
.wp-pin {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: var(--signal-cyan);
  color: var(--text-on-accent);
  font-weight: 800;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 0 8px rgb(var(--cyan-rgb) / calc(0.6 * var(--glow-alpha)));
  border: 2px solid var(--surface-0);
}
.wp-pin span {
  font-size: 12px;
  line-height: 1;
}

/* The preview path: stroke from a token, so the Sunlight theme keeps it readable. */
.mission-map-editor :deep(.planned-path) {
  stroke: var(--warning);
}
.plan-legend {
  position: absolute;
  top: var(--space-sm);
  right: var(--space-sm);
  z-index: 205;
  display: inline-flex;
  align-items: center;
  gap: var(--space-sm);
  padding: var(--space-xs) var(--space-sm);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  background: var(--surface-0);
  color: var(--text);
  font-size: var(--text-small);
  pointer-events: none;
}
.plan-legend__line {
  width: 24px;
  border-top: 3px dashed var(--warning);
}
</style>
