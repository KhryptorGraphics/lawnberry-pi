<template>
  <!--
    A normal-flow strip under the header: it pushes the page down, never covers it,
    and lives outside the dock so the E-stop is untouched. It never starts anything:
    starting is the operator's Start press in Planning.
  -->
  <div class="due-banner">
    <!-- Mounted before any text arrives, so the first reminder is announced. Buttons stay outside it. -->
    <p
      class="visually-hidden"
      role="status"
      aria-live="polite"
      data-testid="due-announcement"
    >
      {{ store.announcement }}
    </p>
    <section
      v-if="items.length"
      class="due-strip"
      aria-labelledby="due-strip-title"
      data-testid="due-banner"
    >
      <h2 id="due-strip-title" class="visually-hidden">Schedules due now</h2>
      <div
        v-for="item in items"
        :key="item.id"
        class="due-row"
        :data-testid="`due-banner-${item.id}`"
      >
        <p class="due-text">
          <strong>{{ dueSentence(item) }}</strong>
        </p>
        <div class="due-actions">
          <router-link
            class="t-btn"
            :to="{ path: '/planning', query: { due: item.id } }"
            :data-testid="`due-open-${item.id}`"
          >
            Open in Planning
          </router-link>
          <button
            type="button"
            class="t-btn"
            :disabled="!!pending[item.id]"
            :data-testid="`due-ack-${item.id}`"
            @click="act(item, 'ack')"
          >
            Acknowledge
          </button>
          <button
            type="button"
            class="t-btn"
            data-tone="warn"
            :disabled="!!pending[item.id]"
            :data-testid="`due-skip-${item.id}`"
            @click="act(item, 'skip')"
          >
            Skip
          </button>
        </div>
        <p
          v-if="errors[item.id]"
          class="t-alert due-error"
          data-tone="fault"
          role="alert"
        >
          {{ errors[item.id] }}
        </p>
      </div>
      <p class="due-row due-note t-muted t-small">{{ SCHEDULES_STATEMENT }} Start it yourself in Planning.</p>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, reactive } from 'vue'
import { SCHEDULES_STATEMENT, dueSentence, useSchedulesStore, type DueItem } from '@/stores/schedules'

const store = useSchedulesStore()
// Acknowledged reminders stay open in Planning; the banner shows the ones nobody has answered.
const items = computed(() => store.due.filter((i) => i.status === 'due'))
const pending = reactive<Record<string, boolean>>({})
const errors = reactive<Record<string, string | null>>({})

async function act(item: DueItem, what: 'ack' | 'skip') {
  pending[item.id] = true
  errors[item.id] = await (what === 'ack' ? store.acknowledge(item.id) : store.skip(item.id))
  pending[item.id] = false
}
</script>

<style scoped>
.due-banner {
  position: relative; /* above the fixed grid backdrop */
  z-index: 1;
}

.due-strip {
  background: color-mix(in srgb, var(--status-warn) 10%, var(--surface-0));
  border-bottom: 2px solid var(--status-warn);
  color: var(--text);
}

.due-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-sm) var(--space-md);
  max-width: 1400px;
  margin: 0 auto;
  padding: var(--space-sm) var(--space-md);
}

.due-row + .due-row:not(.due-note) {
  border-top: 1px solid rgb(var(--yellow-rgb) / 0.35);
}

.due-note {
  padding-top: 0;
}

.due-text {
  flex: 1 1 18rem;
  min-width: 0;
  margin: 0;
  overflow-wrap: anywhere;
}

.due-actions {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-sm);
}

.due-actions .t-btn {
  text-decoration: none;
}

.due-error {
  flex-basis: 100%;
}

@media (max-width: 480px) {
  .due-actions {
    width: 100%;
  }
  .due-actions .t-btn {
    flex: 1 1 auto;
  }
}
</style>
