import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // K2A verification server (server.example.toml port); ws for /api/live
      '/api': { target: 'http://127.0.0.1:8600', ws: true },
    },
  },
})
