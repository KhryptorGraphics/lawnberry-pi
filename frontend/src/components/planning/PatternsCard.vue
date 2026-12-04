<template>
  <section class="t-panel patterns-card" aria-labelledby="patterns-title" data-testid="patterns-card">
    <header class="t-panel__head">
      <h3 id="patterns-title" class="t-panel__title">Mowing patterns</h3>
    </header>
    <div class="t-panel__body">
      <p
        v-if="error"
        class="t-alert"
        data-tone="fault"
        role="alert"
        data-testid="patterns-error"
      >
        {{ error }}
        <button type="button" class="t-btn" @click="load">Retry</button>
      </p>
      <p
        v-else-if="!registry"
        class="t-muted t-text"
        role="status"
        data-testid="patterns-loading"
      >
        Reading the planner's patterns…
      </p>

      <template v-if="registry">
        <p v-if="registry.note" class="t-text" data-testid="patterns-note">{{ registry.note }}</p>
        <p v-if="!registry.patterns.length" class="t-text" data-testid="patterns-empty">
          The planner lists no patterns.
        </p>

        <div
          v-for="p in registry.patterns"
          :key="p.id"
          class="t-sub"
          :data-testid="`pattern-${p.id}`"
        >
          <h4 class="t-sub__title">{{ p.name }}</h4>
          <dl class="t-kv">
            <dt>Missions</dt>
            <dd :data-testid="`pattern-${p.id}-missions`">
              {{ p.used_by_missions ? 'Every mission uses this pattern.' : 'Not used by missions.' }}
            </dd>
            <dt>Preview</dt>
            <dd :data-testid="`pattern-${p.id}-preview`">
              <template v-if="canPreview(p)">Can be previewed on the Maps page.</template>
              <NotAvailable v-else-if="!p.available" compact kind="not-available" what="Preview" :reason="p.reason || 'No reason given.'" />
              <template v-else>The preview cannot compute this pattern.</template>
            </dd>
            <dt>Parameters</dt>
            <dd>
              <ul v-if="p.parameters.length" class="t-list">
                <li v-for="param in p.parameters" :key="param.name">
                  <strong>{{ param.name }}</strong> ({{ param.unit }}): {{ param.min }} to {{ param.max }},
                  default {{ param.default }}. {{ param.description }}
                </li>
              </ul>
              <span v-else class="t-muted">None.</span>
            </dd>
          </dl>
        </div>

        <ul v-if="registry.unsupported_parameters.length" class="t-list t-muted" data-testid="patterns-unsupported">
          <li v-for="u in registry.unsupported_parameters" :key="u.name">
            Not supported by the planner: {{ u.name }} - {{ u.reason }}
          </li>
        </ul>

        <p v-if="!registry.patterns.some(isRecordedPattern)" class="t-text" data-testid="patterns-recorded">
          {{ RECORDED_PATH_UNAVAILABLE }}
        </p>

        <p class="t-text">
          <router-link to="/maps" class="t-btn" data-testid="patterns-maps-link">Preview a plan on the Maps page</router-link>
        </p>
      </template>
    </div>
  </section>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { onMounted, ref } from 'vue'
import { failureMessage } from '@/utils/apiError'
import {
  RECORDED_PATH_UNAVAILABLE,
  canPreview,
  fetchPatterns,
  isRecordedPattern,
  type CoveragePatterns,
} from '@/composables/useCoveragePreview'

const registry = ref<CoveragePatterns | null>(null)
const error = ref<string | null>(null)

async function load() {
  error.value = null
  try {
    registry.value = await fetchPatterns()
  } catch (e) {
    registry.value = null
    error.value = failureMessage(e, "Could not read the planner's patterns")
  }
}

onMounted(load)
</script>

<style scoped>
.patterns-card {
  margin-bottom: var(--space-md);
}
.t-sub__title {
  text-transform: none;
}
.t-alert .t-btn {
  margin-left: var(--space-sm);
}
.t-text .t-btn {
  text-decoration: none;
}
</style>
