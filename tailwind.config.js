/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#0a0d12',
        surface: '#10151c',
        line: '#222a35',
        muted: '#8290a2',
        cyan: '#66d9e8',
      },
    },
  },
  plugins: [],
}
