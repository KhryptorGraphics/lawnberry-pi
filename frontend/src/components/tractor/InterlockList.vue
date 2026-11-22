<template>
  <div class="interlocks">
    <ul class="list" aria-label="Interlocks not met, inactive or unknown">
      <li
        v-for="row in open"
        :key="row.id"
        class="row"
        :data-state="stateOf(row)"
        :data-testid="`interlock-${row.id}`"
      >
        <span class="row-head">
          <span class="row-label">{{ row.label }}</span>
          <span class="row-state">{{ stateWord(row) }}</span>
        </span>
        <span v-if="row.ok === false" class="row-why">
          {{ row.why }}
          <span class="row-blocks">Blocks: {{ blocksText(row.blocks) }}.</span>
        </span>
        <!-- inactive is a known state and a warning, not a pass: it gates nothing. -->
        <span v-else-if="row.inactive" class="row-why">
          {{ row.why }}
          <span class="row-blocks">This protection is not working or is switched off, so it stops nothing.</span>
        </span>
        <span v-else class="row-why">Not known yet.</span>
      </li>
    </ul>
    <!-- The met ones are the quiet majority: one line, open on request. -->
    <details v-if="met.length" class="met" data-testid="interlocks-met">
      <summary>{{ met.length }} met</summary>
      <ul class="list" aria-label="Interlocks met">
        <li
          v-for="row in met"
          :key="row.id"
          class="row"
          data-state="met"
          :data-testid="`interlock-${row.id}`"
        >
          <span class="row-head">
            <span class="row-label">{{ row.label }}</span>
            <span class="row-state">Met</span>
          </span>
        </li>
      </ul>
    </details>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { Blocks, InterlockRow } from '@/utils/tractorInterlocks'

const props = defineProps<{ rows: InterlockRow[] }>()

// What is in the way is open; what is fine is folded, so a phone shows the problem first.
const open = computed(() => [
  ...props.rows.filter((r) => r.ok === false),
  ...props.rows.filter((r) => r.ok === null && r.inactive),
  ...props.rows.filter((r) => r.ok === null && !r.inactive),
])
const met = computed(() => props.rows.filter((r) => r.ok === true))
const stateOf = (r: InterlockRow) =>
  r.inactive ? 'inactive' : r.ok === null ? 'unknown' : r.ok ? 'met' : 'unmet'

const stateWord = (r: InterlockRow) =>
  r.inactive ? 'Inactive' : r.ok === null ? 'Unknown' : r.ok ? 'Met' : 'Not met'

const BLOCKS_WORDS: Record<Blocks, string> = {
  start: 'cranking',
  blade: 'engaging the blade',
  drive: 'driving',
  clear: 'clearing the E-stop',
  authorize: 'authorising',
}
const blocksText = (blocks: Blocks[]) => blocks.map((b) => BLOCKS_WORDS[b]).join(', ')
</script>

<style scoped>
.list { list-style: none; display: flex; flex-direction: column; gap: var(--space-sm); padding: 0; margin: 0; }
.met summary { display: flex; align-items: center; min-height: var(--touch-min); cursor: pointer; color: var(--accent-green); font-weight: 600; }
.met .list { margin-bottom: var(--space-sm); }
.row {
  display: flex;
  flex-direction: column;
  gap: var(--space-xs);
  padding: var(--space-sm) var(--space-md);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  background: var(--surface-0);
}
.row-head { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-sm); }
.row-label { color: var(--text); }
.row-state { font-weight: 700; font-size: var(--text-label); white-space: nowrap; }
.row-why { color: var(--text); font-size: var(--text-label); overflow-wrap: anywhere; }
.row-blocks { display: block; color: var(--text-muted); }
/* State is words first; colour and border only reinforce it. */
.row[data-state='met'] .row-state { color: var(--accent-green); }
.row[data-state='unmet'] { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.1); }
.row[data-state='unmet'] .row-state { color: var(--status-fault-text); }
.row[data-state='unknown'] { border-style: dashed; }
.row[data-state='inactive'] { border-style: dashed; border-color: var(--warning); background: rgb(var(--amber-rgb) / 0.1); }
.row[data-state='inactive'] .row-state { color: var(--warning); }
.row[data-state='unknown'] .row-state { color: var(--status-unknown); }
</style>
