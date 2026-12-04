<template>
  <section class="t-panel teach__list" aria-labelledby="teach-list-title" data-testid="teach-recordings">
    <header class="t-panel__head"><h2 id="teach-list-title" class="t-panel__title">Recordings</h2></header>
    <div class="t-panel__body">
      <p v-if="store.listError" class="t-alert" data-tone="fault" role="alert">
        <span class="t-alert__lead">{{ store.listError }}</span>
        <button type="button" class="t-btn teach__retry" @click="store.loadRecordings()">Retry</button>
      </p>
      <p v-else-if="!store.recordings.length" class="t-muted t-text" data-testid="teach-no-recordings">
        No recordings yet. Start one above, then drive the mower by hand.
      </p>
      <ul v-else class="teach__rows">
        <li v-for="r in store.recordings" :key="r.id" class="teach__row" :data-testid="`teach-row-${r.id}`">
          <div class="teach__row-text">
            <strong>{{ r.name }}</strong>
            <span class="t-muted">
              {{ KIND_WORDS[r.kind]?.label ?? r.kind }}, {{ r.points }} points, {{ r.distance_m.toFixed(1) }} m,
              {{ r.state === 'saved' && r.saved ? `saved as ${r.saved.type === 'zone' ? 'a zone' : 'a job'}` : r.state }}
            </span>
          </div>
          <button v-if="r.id !== store.status?.recording_id" type="button" class="t-btn" :aria-label="`Delete the recording ${r.name}`" :disabled="!!store.busy" @click="remove(r.id, r.name)">
            Delete
          </button>
        </li>
      </ul>
    </div>
  </section>
</template>

<script setup lang="ts">
// The list of teach recordings with their delete button (moved out of TeachView unchanged).
import { useTeachStore } from '@/stores/teach'
import { useConfirmStore } from '@/stores/confirm'
import { KIND_WORDS } from '@/types/teach'

const store = useTeachStore()
const confirm = useConfirmStore()

async function remove(id: string, name: string) {
  const ok = await confirm.ask({
    title: 'Delete this recording?',
    message: `"${name}" is deleted from the recordings list. A zone or job already saved from it stays.`,
    confirmLabel: 'Delete',
    cancelLabel: 'Keep it',
    danger: true,
  })
  if (ok) await store.remove(id)
}
</script>

<style scoped>
.teach__retry {
  margin-inline-start: var(--space-sm);
}
.teach__rows {
  display: grid;
  gap: var(--space-sm);
  margin: 0;
  padding: 0;
  list-style: none;
}
.teach__row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-sm);
  padding-bottom: var(--space-sm);
  border-bottom: 1px solid var(--border);
}
.teach__row-text {
  display: grid;
  min-width: 0;
  overflow-wrap: anywhere;
}
</style>
