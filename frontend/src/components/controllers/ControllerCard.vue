<template>
  <PanelCard
    :title="controller.title"
    :title-id="`ctrl-${controller.side}-title`"
    :tone="peerFault ? 'fault' : null"
  >
    <template #badge>
      <StatusBadge v-if="controller.side === 'local'" tone="signal" text="This backend" />
      <StatusBadge :tone="controller.role ? 'signal' : 'unknown'" :text="roleLabel(controller.role)" prefix="Role" />
      <StatusBadge
        v-if="controller.side === 'peer'"
        :tone="peerView.tone"
        :text="peerView.text"
        prefix="Heartbeat"
      />
    </template>

    <dl v-if="controller.side === 'local'" class="t-kv" :data-testid="`facts-${controller.side}`">
      <dt>Role</dt>
      <dd>
        <template v-if="status.local.role">
          {{ roleLabel(status.local.role) }}<template v-if="hardware">, {{ hardware }}</template>
        </template>
        <template v-else>Not set. {{ status.local.detail ?? 'controllers.local.role is not configured.' }}</template>
      </dd>
      <dt>Host</dt>
      <dd>{{ status.local.hostname ?? 'not reported' }}</dd>
      <dt>Board</dt>
      <dd>{{ status.local.board_model ?? 'no board model reported' }}</dd>
      <dt>Backend up for</dt>
      <dd data-testid="local-uptime">{{ formatAge((status.local.uptime_s + receivedAgeS) * 1000) }}</dd>
      <dt>Version</dt>
      <dd>
        {{ status.local.version ?? 'not reported (package not installed)'
        }}<span v-if="status.local.commit" class="t-muted">, commit {{ status.local.commit }}</span>
      </dd>
      <dt>Session id</dt>
      <dd>{{ status.local.boot_id ?? 'none: the heartbeat is not configured' }}</dd>
    </dl>

    <dl v-else class="t-kv" :data-testid="`facts-${controller.side}`">
      <dt>Role</dt>
      <dd>
        <template v-if="status.peer.role">
          {{ roleLabel(status.peer.role) }}<template v-if="hardware">, {{ hardware }}</template>
        </template>
        <template v-else>Not known: this backend's own role is not set.</template>
      </dd>
      <dt>Heartbeat</dt>
      <dd>{{ status.peer.detail ?? peerView.text }}</dd>
      <dt>Reports its state as</dt>
      <dd>
        <StatusBadge v-if="reported" :tone="reported.tone" :text="reported.text" prefix="Peer reports" />
        <template v-else>not reported</template>
      </dd>
      <dt>Fault flags</dt>
      <dd>{{ faultFlags }}</dd>
      <dt>Session id</dt>
      <dd>{{ status.peer.boot_id ?? 'not heard yet' }}</dd>
      <dt>Last sequence</dt>
      <dd>{{ status.peer.sequence ?? 'none received' }}</dd>
    </dl>
    <p v-if="controller.side === 'peer'" class="t-muted t-small t-text">
      Uptime, version and host are not carried by the heartbeat, so this page cannot show them for the other
      controller.
    </p>

    <section class="t-sub" :aria-labelledby="`chain-${controller.side}-title`">
      <h3 :id="`chain-${controller.side}-title`" class="t-sub__title">Output chain</h3>
      <p class="t-muted t-small t-text">
        Commanded is what this controller asked for. Contact is what was measured. A contact that says "No
        read-back" is not sensed, so a commanded state is not proof the circuit followed it.
      </p>
      <div
        v-for="row in OUTPUTS"
        :key="row.key"
        class="relay"
        :data-testid="`relay-${controller.side}-${row.key}`"
      >
        <h4 class="relay__name">{{ row.label }}</h4>
        <div class="relay__states">
          <StatusBadge
            :tone="commanded(row.key).tone"
            :text="commanded(row.key).text"
            prefix="Commanded"
          />
          <StatusBadge :tone="contact(row.key).tone" :text="contact(row.key).text" prefix="Contact" />
        </div>
        <NotAvailable
          v-if="notLive(row.key)"
          compact
          :kind="outputs[row.key].commanded === 'not_configured' ? 'not-configured' : 'not-wired'"
          :what="row.label"
          :reason="outputs[row.key].detail"
          :action="RELAY_ACTION[outputs[row.key].commanded === 'not_configured' ? 'cfg' : 'wire']"
          :data-testid="`relay-${controller.side}-${row.key}-na`"
        />
        <p v-else class="t-muted t-small t-text">{{ outputs[row.key].detail }}</p>
      </div>
    </section>
  </PanelCard>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed } from 'vue'
import type { ControllersStatus } from '@/types/controllers'
import {
  failoverBadge,
  peerBadge,
  relayCommandedBadge,
  relayContactBadge,
  roleHardware,
  roleLabel,
  type ControllerSlot,
} from '@/utils/controllerView'
import { formatAge } from '@/utils/freshness'
import PanelCard from './PanelCard.vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{
  controller: ControllerSlot
  status: ControllersStatus
  /** seconds since this page received the status; local uptime counts on from it */
  receivedAgeS: number
}>()

const OUTPUTS = [
  { key: 'pto', label: 'Blade (PTO) relay' },
  { key: 'engine_stop', label: 'Engine-stop contact' },
] as const

const outputs = computed(() => props.status.relays[props.controller.side])
// An output that is not configured or not wired has no pin or no circuit behind it. The
// reason is the backend's own sentence (an unassigned pin, a bus that is not enabled, ...).
const notLive = (key: 'pto' | 'engine_stop') =>
  ['not_configured', 'not_wired'].includes(outputs.value[key].commanded) ||
  outputs.value[key].contact === 'not_wired'
const RELAY_ACTION = {
  cfg: 'Assign the relay GPIO pin in the controller config; the pins are an open decision.',
  wire: 'Wire the relay, then say so in the controller config. Until then nothing here is real.',
} as const
const commanded = (key: 'pto' | 'engine_stop') => relayCommandedBadge(outputs.value[key].commanded)
const contact = (key: 'pto' | 'engine_stop') => relayContactBadge(outputs.value[key].contact)

const hardware = computed(() => roleHardware(props.controller.role))
const peerView = computed(() => peerBadge(props.status.peer.status))
const peerFault = computed(() => props.controller.side === 'peer' && props.status.peer.status === 'lost')
const reported = computed(() =>
  props.status.peer.reported_state === null ? null : failoverBadge(props.status.peer.reported_state)
)
const faultFlags = computed(() => {
  const bits = props.status.peer.reported_fault_bits
  if (bits === null) return 'not reported'
  return bits === 0 ? 'none set (0)' : `0x${bits.toString(16).padStart(2, '0')}`
})
</script>

<style scoped>
.relay {
  display: grid;
  gap: var(--space-xs);
  padding: var(--space-sm) 0;
}
.relay + .relay {
  border-top: 1px solid rgb(var(--cyan-rgb) / 0.15);
}
.relay__name {
  margin: 0;
  font-size: var(--text-body);
  font-weight: 700;
  color: var(--text);
}
.relay__states {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-xs) var(--space-sm);
}
</style>
