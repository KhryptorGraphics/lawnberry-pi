<template>
  <div class="patterns-card">
    <div class="card">
      <div class="card-header">
        <h3>Mowing Patterns</h3>
      </div>
      <div class="card-body">
        <p class="empty-state" data-testid="patterns-unavailable">
          Not available. The coverage planner builds the path from the zone outline, and the backend exposes no
          list of patterns and no efficiency or coverage figures. A job does not store a pattern either, so
          there is nothing to choose here.
        </p>
      </div>
    </div>
  </div>
</template>

<style scoped>
.card {
  background: var(--secondary-dark);
  border: 1px solid var(--primary-light);
  border-radius: 8px;
  margin-bottom: 1rem;
}
.card-header {
  background: var(--primary-dark);
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--primary-light);
  border-radius: 8px 8px 0 0;
}
.card-header h3 { margin: 0; color: var(--accent-green); font-size: 1.25rem; }
.card-body { padding: 1.5rem; }
.empty-state { color: var(--text-muted); margin: 0; }
</style>
