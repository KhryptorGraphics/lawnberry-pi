/// <reference types="vite/client" />

declare module '*.vue' {
  import type { DefineComponent } from 'vue'
  const component: DefineComponent<{}, {}, any>
  export default component
}

interface Window {
  /** The route progress bar (components/TopProgress.vue); absent until it is mounted. */
  __TopProgress?: { start: () => void; done: () => void }
}