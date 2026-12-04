<template>
  <div class="waypoint-list">
    <div class="header-row">
      <h2>Waypoints</h2>
      <div v-if="missionStore.waypoints.length" class="list-actions">
        <button class="btn btn-xs" @click="undoLast">Undo last</button>
        <button class="btn btn-xs btn-danger" @click="clearAll">Clear all</button>
      </div>
    </div>
    <Draggable
      v-model="localWaypoints"
      tag="ul"
      item-key="id"
      @end="onDragEnd"
    >
      <template #item="{ element: waypoint, index }">
        <li class="waypoint-item">
          <span>Waypoint {{ index + 1 }}: ({{ waypoint.lat.toFixed(4) }}, {{ waypoint.lon.toFixed(4) }})</span>
          <div class="waypoint-controls">
            <label>Blade On: <input v-model="waypoint.blade_on" type="checkbox" @change="updateWaypoint(waypoint)"></label>
            <label>Speed: <input
              v-model.number="waypoint.speed"
              type="range"
              min="0"
              max="100"
              @change="updateWaypoint(waypoint)"
            > {{ waypoint.speed }}%</label>
            <button @click="removeWaypoint(waypoint.id)">Remove</button>
          </div>
        </li>
      </template>
    </Draggable>
    <div v-if="missionStore.waypoints.length === 0">
      <p>Click on the map to add waypoints.</p>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue';
import { useMissionStore } from '@/stores/mission';
import type { Waypoint } from '@/stores/mission';
import { VueDraggableNext as Draggable } from 'vue-draggable-next';
import { useConfirmStore } from '@/stores/confirm';

const missionStore = useMissionStore();
const confirmStore = useConfirmStore();
const localWaypoints = ref([...missionStore.waypoints]);

watch(() => missionStore.waypoints, (newWaypoints) => {
  localWaypoints.value = [...newWaypoints];
}, { deep: true });

const removeWaypoint = (id: string) => {
  missionStore.removeWaypoint(id);
};

const updateWaypoint = (waypoint: Waypoint) => {
  missionStore.updateWaypoint(waypoint);
};

const onDragEnd = () => {
  missionStore.reorderWaypoints(localWaypoints.value);
};

async function clearAll() {
  if (missionStore.waypoints.length && await confirmStore.ask('Clear all waypoints?')) {
    missionStore.clearWaypoints();
  }
}

function undoLast() {
  missionStore.removeLastWaypoint();
}
</script>

<style scoped>
.waypoint-list ul {
  list-style-type: none;
  padding: 0;
}
.waypoint-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.5rem;
  border-bottom: 1px solid var(--border-strong);
  cursor: grab;
}
.waypoint-controls {
  display: flex;
  gap: 1rem;
  align-items: center;
}
.header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: .5rem;
}
.btn { padding: .25rem .5rem; border: 1px solid var(--primary-light); background: var(--primary-dark); color: var(--text-color); border-radius: 4px; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; }
.btn-xs { font-size: .75rem; min-height: 44px; min-width: 44px; }
.btn-danger { background: rgb(var(--danger-rgb) / 0.25); border-color: var(--danger); color: var(--text); }
.list-actions { display: flex; gap: .5rem; }
</style>
