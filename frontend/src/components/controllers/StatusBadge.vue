<template>
  <span class="badge" :data-tone="tone" :class="{ 'badge--stale': stale }">
    <span v-if="tone !== 'unknown'" class="badge__dot" aria-hidden="true" />
    <span v-if="prefix" class="visually-hidden">{{ prefix }}: </span>{{ text }}
  </span>
</template>

<script setup lang="ts">
import type { Tone } from '@/utils/controllerView'

// One status readout for the Controllers page. The tone is a colour AND a
// shape: unknown is dashed with no dot, simulated is filled and hatched, a
// stale reading is dashed too. The words always carry the meaning.
withDefaults(
  defineProps<{
    tone: Tone
    text: string
    /** Read out before the text by a screen reader, e.g. "Peer". */
    prefix?: string
    stale?: boolean
  }>(),
  { prefix: undefined, stale: false }
)
</script>

<style scoped>
.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  max-width: 100%;
  min-height: 28px;
  padding: 2px 12px;
  color: var(--tone);
  background: rgb(var(--cyan-rgb) / 0.05);
  border: 1px solid var(--tone);
  clip-path: polygon(5px 0, 100% 0, calc(100% - 5px) 100%, 0 100%);
  font-family: var(--font-mono);
  font-size: var(--text-small);
  font-weight: 700;
  letter-spacing: var(--tracking-label);
  text-transform: uppercase;
  overflow-wrap: anywhere;
}

.badge[data-tone='fault'] {
  color: var(--status-fault-text);
  background: color-mix(in srgb, var(--status-fault) 22%, var(--surface-0));
  border-width: 2px;
}

.badge[data-tone='unknown'],
.badge--stale {
  border-style: dashed;
}

.badge[data-tone='sim'] {
  color: var(--text-on-accent);
  border-width: 2px;
  background:
    repeating-linear-gradient(135deg, color-mix(in srgb, var(--void-black) 12%, transparent) 0 6px, transparent 6px 12px),
    var(--status-sim);
}

.badge__dot {
  flex: none;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: currentColor;
}
</style>
