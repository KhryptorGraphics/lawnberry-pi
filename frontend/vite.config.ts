import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

// https://vitejs.dev/config/
export default defineConfig(({ mode }) => ({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src'),
    },
  },
  server: {
    host: '0.0.0.0',
    port: 3000,
    proxy: {
      // Same backend port as production (server.mjs, systemd: 8081).
      '/api': {
        target: process.env.BACKEND_URL || 'http://127.0.0.1:8081',
        changeOrigin: true,
        ws: true, // WebSocket proxying for /api/v2/ws/*
      },
    },
  },
  build: {
    outDir: 'dist',
    // Prod build ships to an operator-facing device; don't expose readable
    // source maps there. Dev/staging builds keep them for debugging.
    sourcemap: mode !== 'production',
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ['vue', 'vue-router', 'pinia'],
          utils: ['axios'],
        },
      },
    },
  },
}))