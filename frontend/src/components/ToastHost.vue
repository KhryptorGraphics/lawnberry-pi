<template>
  <div class="toast-host" aria-live="polite" aria-atomic="true">
    <div
      v-for="t in toasts"
      :key="t.id"
      class="toast"
      :class="t.type"
      role="status"
      tabindex="0"
      @click="dismiss(t.id)"
      @keydown.enter="dismiss(t.id)"
      @keydown.space.prevent="dismiss(t.id)"
    >
      <span class="icon">{{ iconFor(t.type) }}</span>
      <span class="msg">{{ t.message }}</span>
      <button class="close" aria-label="Dismiss" @click.stop="dismiss(t.id)">×</button>
    </div>
  </div>
</template>

<script setup lang="ts">
import { storeToRefs } from 'pinia'
import { useToastStore } from '@/stores/toast'

const toast = useToastStore()
const { toasts } = storeToRefs(toast)
const dismiss = (id: number) => toast.dismiss(id)
const iconFor = (t?: string) => t === 'success' ? '✅' : t === 'error' ? '❌' : t === 'warning' ? '⚠️' : 'ℹ️'
</script>

<style scoped>
.toast-host {
  position: fixed;
  right: 1rem;
  top: 4.75rem; /* below the header, clear of the menu button */
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  z-index: 2000;
}
.toast {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.75rem 1rem;
  border-radius: 8px;
  backdrop-filter: blur(6px);
  box-shadow: 0 6px 24px rgba(0,0,0,0.2);
  border: 1px solid rgba(255,255,255,0.15);
  background: rgba(20,20,20,0.8);
  color: var(--text);
  min-width: 280px;
  animation: slideIn .25s ease, fadeOut .3s ease 4s forwards;
}
.toast .icon { filter: drop-shadow(0 0 8px currentColor); }
.toast .msg {
  flex: 1;
  font-weight: 600;
}
.toast .close {
  appearance: none;
  background: transparent;
  color: inherit;
  border: none;
  font-size: 1.1rem;
  cursor: pointer;
  min-height: 44px;
  min-width: 44px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.toast.success { border-color: rgb(var(--mint-rgb) / 0.6); color: var(--accent-green); }
.toast.error { border-color: rgb(var(--danger-rgb) / 0.6); color: var(--danger); }
.toast.warning { border-color: rgb(var(--amber-rgb) / 0.6); color: var(--warning); }
.toast.info { border-color: rgb(var(--cyan-rgb) / 0.6); color: var(--signal-cyan); }

@keyframes slideIn { from { transform: translateY(-10px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }
@keyframes fadeOut { to { opacity: 0; transform: translateY(-10px); } }

@media (prefers-reduced-motion: reduce) {
  .toast { animation: none !important; }
}
</style>
