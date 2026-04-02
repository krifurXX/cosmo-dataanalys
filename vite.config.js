import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    port: 5199,
  },
  resolve: {
    alias: {
      '@': '/node_modules/@cosmograph/cosmograph',
    },
  },
})
