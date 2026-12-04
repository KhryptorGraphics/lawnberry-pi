<template>
  <section class="t-panel" :data-tone="tone" :aria-labelledby="titleId">
    <header class="t-panel__head">
      <component :is="`h${level}`" :id="titleId" class="t-panel__title">{{ title }}</component>
      <div v-if="$slots.badge" class="head-badges"><slot name="badge" /></div>
    </header>
    <div class="t-panel__body"><slot /></div>
  </section>
</template>

<script setup lang="ts">
import type { Tone } from '@/utils/controllerView'

// The Terminal panel shell used by every block on the Controllers page. The
// panel takes a state colour on its border only when it has something to say
// (fault, warn); otherwise it stays plain cyan.
withDefaults(
  defineProps<{
    title: string
    titleId: string
    level?: 2 | 3
    tone?: Tone | null
  }>(),
  { level: 2, tone: null }
)
</script>

<style scoped>
.head-badges {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-xs) var(--space-sm);
  align-items: center;
  min-width: 0;
}
/* The Terminal's one quiet "still scanning" tell; static in Sunlight and reduced motion. */
.t-panel::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--signal-cyan), transparent);
  animation: panelScan 3s linear infinite;
  animation-play-state: var(--ambient-motion);
  pointer-events: none;
}
@keyframes panelScan {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(100%); }
}
@media (prefers-reduced-motion: reduce) {
  .t-panel::before { animation: none; }
}
</style>
