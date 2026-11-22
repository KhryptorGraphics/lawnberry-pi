<template>
  <PanelCard title="Steering source" title-id="mux-title" :tone="null">
    <template #badge>
      <StatusBadge :tone="view.tone" :text="view.text" prefix="Steering source" />
    </template>
    <p class="t-text">
      Which controller's signal the servo multiplexer passes to the steering servos.
    </p>
    <p class="t-alert" :data-tone="mux.source === 'not_wired' || mux.source === 'unknown' ? 'unknown' : mux.simulated ? 'sim' : 'signal'" data-testid="mux-detail">
      <span v-if="mux.simulated" class="t-alert__lead">Simulated value, not read from the mower.</span>
      {{ mux.detail }}
    </p>
  </PanelCard>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { ServoMux } from '@/types/controllers'
import { muxBadge } from '@/utils/controllerView'
import PanelCard from './PanelCard.vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{ mux: ServoMux }>()
const view = computed(() => muxBadge(props.mux.source, props.mux.simulated))
</script>
