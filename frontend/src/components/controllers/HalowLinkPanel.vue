<template>
  <PanelCard title="HaLow radio link" title-id="halow-title" :tone="null">
    <template #badge>
      <StatusBadge
        :tone="overall.tone"
        :text="overall.text"
        prefix="HaLow"
      />
    </template>
    <p class="t-text">
      Each controller has its own HaLow link to an access point. Today both are on one access point; a second
      one on another channel is planned, so these are reported per controller.
    </p>
    <NotAvailable
      v-if="halow.state === 'unavailable'"
      kind="not-available"
      what="HaLow link status"
      :reason="halow.detail"
      action="Check the backend log for &quot;HaLow link service failed to start&quot;."
      data-testid="halow-unavailable"
    />
    <p v-else class="t-text t-muted" data-testid="halow-detail">{{ halow.detail }}</p>

    <div class="links">
      <section
        v-for="link in links"
        :key="link.slot.side"
        class="t-sub link"
        :aria-labelledby="`halow-${link.slot.side}-title`"
        :data-testid="`halow-${link.slot.side}`"
      >
        <h3 :id="`halow-${link.slot.side}-title`" class="t-sub__title">{{ link.slot.title }}</h3>
        <p>
          <StatusBadge :tone="link.view.tone" :text="link.view.text" prefix="HaLow link" />
        </p>
        <p
          v-if="!link.view.documented && link.link.state !== 'unknown' && !KNOWN.has(link.link.state)"
          class="t-muted t-small t-text"
        >
          "{{ link.link.state }}" is not a state the controller API documents, so it is shown as reported and
          not treated as healthy.
        </p>
        <p v-if="!link.showFields" class="t-muted t-text">No link report for this controller.</p>
        <dl v-else class="t-kv">
          <dt>Interface</dt>
          <dd>{{ link.link.interface ?? 'not reported' }}</dd>
          <dt>Associated</dt>
          <dd>{{ yesNoUnknown(link.link.associated) }}</dd>
          <dt>Peer reachable</dt>
          <dd>{{ yesNoUnknown(link.link.peer_reachable) }}</dd>
          <dt>Probe address</dt>
          <dd>{{ link.link.peer_addr ?? 'not reported' }}</dd>
          <dt>Round trip</dt>
          <dd>{{ formatNumber(link.link.rtt_ms, 1, 'ms') }}</dd>
          <dt>Failed probes in a row</dt>
          <dd>{{ link.link.consecutive_failures ?? 'not reported' }}</dd>
          <dt>Reconnects tried</dt>
          <dd>{{ link.link.reconnect_attempts ?? 'not reported' }}</dd>
          <dt>Last error</dt>
          <dd>{{ link.link.last_error ?? 'none reported' }}</dd>
          <dt>State changed</dt>
          <dd>{{ when(link.link.last_change) }}</dd>
          <dt>Last checked</dt>
          <dd>{{ when(link.link.last_checked) }}</dd>
          <dt>Recovery</dt>
          <dd data-testid="halow-recovery-mode">{{ recoveryMode(link.link.recovery_mode) }}</dd>
          <dt>Recovery allowed</dt>
          <dd>{{ recoveryPermitted(link.link.recovery_permitted) }}</dd>
        </dl>
      </section>
    </div>
  </PanelCard>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed } from 'vue'
import type { ControllersStatus, HalowLink } from '@/types/controllers'
import {
  controllerSlots,
  formatNumber,
  halowBadge,
  yesNoUnknown,
  type Badge,
  type ControllerSlot,
} from '@/utils/controllerView'
import PanelCard from './PanelCard.vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{ status: ControllersStatus }>()

const KNOWN = new Set(['unavailable', 'up', 'degraded', 'down', 'unknown'])
const halow = computed(() => props.status.halow)

interface LinkRow {
  slot: ControllerSlot
  link: HalowLink
  view: ReturnType<typeof halowBadge>
  showFields: boolean
}

function hasAnyValue(l: HalowLink): boolean {
  return [l.interface, l.associated, l.peer_reachable, l.peer_addr, l.rtt_ms, l.consecutive_failures,
    l.reconnect_attempts, l.last_error, l.last_change, l.last_checked, l.recovery_mode ?? null,
    l.recovery_permitted ?? null].some((v) => v !== null)
}

const links = computed<LinkRow[]>(() =>
  controllerSlots(props.status).map((slot) => {
    const link = props.status.halow.links[slot.side]
    const view = halowBadge(link)
    // 'unavailable' with nothing in it is one honest line, not ten "not reported" rows.
    return { slot, link, view, showFields: link.state !== 'unavailable' || hasAnyValue(link) }
  })
)

const overall = computed<Badge>(() => {
  // A link nothing reports (the peer's, always) cannot pull a reported link's verdict down to
  // "Unavailable", nor can it count as up.
  const reported = links.value.filter((l) => l.link.state !== 'unavailable').map((l) => l.view)
  if (reported.length === 0) return { tone: 'unknown', text: 'Unavailable', short: 'Unavailable' }
  const worst = reported.find((v) => v.tone === 'fault') ?? reported.find((v) => v.tone === 'warn') ?? reported.find((v) => v.tone === 'unknown')
  if (worst) return worst
  return reported.length === links.value.length
    ? { tone: 'ok', text: 'Both links up', short: 'Up' }
    : { tone: 'ok', text: 'This controller up, peer not reported', short: 'Up' }
})

function recoveryMode(mode: string | null | undefined): string {
  if (mode === 'observe') return 'observe only: the privileged link service repairs it'
  if (mode === 'actuate') return 'this backend repairs it'
  return mode ?? 'not reported'
}

function recoveryPermitted(v: boolean | null | undefined): string {
  if (v === undefined) return 'not reported'
  return v === null ? 'not determined yet' : v ? 'yes' : 'no'
}

function when(iso: string | null): string {
  if (iso === null) return 'not reported'
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString([], { hour12: false })
}
</script>

<style scoped>
.links {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 18rem), 1fr));
  gap: var(--space-md);
}
.link + .link {
  padding-top: 0;
  border-top: 0;
}
.link {
  padding: var(--space-sm) var(--space-md);
  border: 1px solid rgb(var(--cyan-rgb) / 0.25);
  border-radius: var(--radius-md);
  align-content: start;
}
.link p {
  margin: 0;
}
</style>
