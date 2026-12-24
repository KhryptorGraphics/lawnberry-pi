<template>
  <section class="t-panel not-configured" data-tone="unknown" aria-labelledby="not-configured-title" data-testid="not-configured">
    <header class="t-panel__head">
      <h2 id="not-configured-title" class="t-panel__title">Controller link not configured</h2>
      <StatusBadge tone="unknown" text="Not configured" prefix="Heartbeat" />
    </header>
    <div class="t-panel__body">
      <NotAvailable
        kind="not-configured"
        what="Controller link"
        reason="This backend cannot see the other controller until the settings below are made. Until then the peer, the heartbeat and the failover state read &quot;Not configured&quot;, and this page cannot tell whether the other controller is alive."
        action="Set the missing items below, then restart the backend at the mower."
      />
      <section v-if="missing.length" class="t-sub" aria-labelledby="missing-title">
        <h3 id="missing-title" class="t-sub__title">Missing, as the backend reports it</h3>
        <ul class="t-list" data-testid="missing-list">
          <li v-for="item in missing" :key="item">
            <!-- break after a dot, not in the middle of a word -->
            <code><template v-for="(part, i) in item.split('.')" :key="i">{{ part }}<template v-if="i < item.split('.').length - 1">.<wbr></template></template></code>
          </li>
        </ul>
      </section>
      <p v-else class="t-muted t-text">The backend did not list what is missing.</p>
      <p v-if="localDetail" class="t-text" data-testid="local-detail">{{ localDetail }}</p>
      <p class="t-muted t-small t-text">
        These are set in <code>config/controllers.yaml</code> and the backend's environment on the controller,
        and take effect when the backend restarts. This page cannot change them, and it cannot restart the
        backend: do that only with physical access to the mower, because a restart has dropped the Pi off HaLow
        until it was power-cycled. The mower platform does not enable until they are set: losing the other
        controller stops the mower, and without the heartbeat nobody would notice the loss.
      </p>
    </div>
  </section>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed } from 'vue'
import type { ControllersStatus } from '@/types/controllers'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{ status: ControllersStatus }>()

const missing = computed(() => props.status.heartbeat.missing)
// local.detail repeats the role key when role is also in `missing`; show it only when it adds something.
const localDetail = computed(() => {
  const detail = props.status.local.detail
  if (!detail) return null
  return missing.value.some((m) => m.includes('local.role')) ? null : detail
})
</script>

<style scoped>
.not-configured {
  border-style: dashed;
}
code {
  font-family: var(--font-mono);
  overflow-wrap: break-word;
}
</style>
