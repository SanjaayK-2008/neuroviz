import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  define: {
    global: 'globalThis',
  },
  build: {
    // The custom Plotly bundle is lazy-loaded and compresses to about 423 KB.
    chunkSizeWarningLimit: 1250,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/@tensorflow/tfjs-core/')) return 'tensorflow-core'
          if (id.includes('/node_modules/@tensorflow/tfjs-layers/')) return 'tensorflow-layers'
          if (id.includes('/node_modules/@tensorflow/tfjs-backend-cpu/')) return 'tensorflow-cpu'
        },
      },
    },
  },
})
