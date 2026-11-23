<template>
  <PanelCard title="Steering source" title-id="mux-title" :tone="null">
    <template #badge>
      <StatusBadge :tone="view.tone" :text="view.text" prefix="Steering source" />
    </template>
    <p class="t-text">
      Which controller's signal the servo multiplexer passes to the steering servos.
    </p>
    <NotAvailable
      v-if="mux.simulated || mux.source === 'not_wired' || mux.source === 'unknown'"
      :kind="mux.simulated ? 'simulated' : mux.source === 'not_wired' ? 'not-wired' : 'not-available'"
      what="Steering source read-back"
      :reason="mux.simulated ? `Simulated value, not read from the mower. ${mux.detail}` : mux.detail"
      :action="mux.simulated ? null : 'Decide the multiplexer supply and wire its select line to a controller input.'"
      data-testid="mux-detail"
    />
    <p v-else class="t-alert" data-tone="signal" data-testid="mux-detail">{{ mux.detail }}</p>
  </PanelCard>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed } from 'vue'
import type { ServoMux } from '@/types/controllers'
import { muxBadge } from '@/utils/controllerView'
import PanelCard from './PanelCard.vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{ mux: ServoMux }>()
const view = computed(() => muxBadge(props.mux.source, props.mux.simulated))
</script>
