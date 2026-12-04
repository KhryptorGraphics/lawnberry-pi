<template>
  <div v-show="visible" class="top-progress">
    <div class="bar" :style="{ transform: `scaleX(${width / 100})` }" />
  </div>
</template>

<script setup lang="ts">
import { ref, onUnmounted } from 'vue'

const visible = ref(false)
const width = ref(0)
let timer: number | null = null

function start() {
  visible.value = true
  width.value = 10
  if (timer) window.clearInterval(timer)
  timer = window.setInterval(() => {
    width.value = Math.min(98, width.value + Math.random() * 8)
  }, 200)
}

function done() {
  if (timer) { window.clearInterval(timer); timer = null }
  width.value = 100
  setTimeout(() => { visible.value = false; width.value = 0 }, 200)
}

// Expose control for router hooks
// @ts-expect-error - window.__TopProgress is not part of the lib.dom Window type
window.__TopProgress = { start, done }

onUnmounted(() => { if (timer) window.clearInterval(timer) })
</script>

<style scoped>
.top-progress {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  height: 3px;
  z-index: 3000;
}
.bar {
  height: 100%;
  width: 100%;
  transform-origin: left;
  background: linear-gradient(90deg, var(--accent-green), var(--signal-cyan), var(--reactor-magenta));
  box-shadow: 0 0 12px rgb(var(--mint-rgb) / calc(0.6 * var(--glow-alpha)));
  transition: transform .2s ease;
}
</style>
