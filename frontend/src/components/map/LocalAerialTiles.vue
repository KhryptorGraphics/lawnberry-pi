<template>
  <!-- One layer per downloaded region, limited to its box, so nothing is asked
       for outside what this mower holds. Must sit inside an LMap. -->
  <LTileLayer
    v-for="region in regions"
    :key="`${region.id}:${region.downloaded_at}`"
    :url="layer.url"
    :attribution="layer.attribution"
    :min-zoom="layer.minZoom"
    :max-zoom="layer.maxZoom"
    :options="{
      zIndex: 5,
      minNativeZoom: layer.nativeZoom,
      maxNativeZoom: layer.nativeZoom,
      bounds: [[region.bbox[1], region.bbox[0]], [region.bbox[3], region.bbox[2]]],
    }"
  />
</template>

<script setup lang="ts">
import { onMounted } from 'vue'
import { LTileLayer } from '@vue-leaflet/vue-leaflet'
import { useLocalImagery } from '@/composables/useLocalImagery'
import type { TileLayerOverlay } from '@/utils/mapProviders'

defineProps<{ layer: TileLayerOverlay }>()

const { regions, loaded, refresh } = useLocalImagery()
onMounted(() => {
  if (!loaded.value) void refresh()
})
</script>
