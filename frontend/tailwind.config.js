/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        display: ['Georgia', 'serif'],
        body: ['"Noto Sans SC"', 'ui-sans-serif', 'sans-serif'],
      },
    },
  },
  plugins: [],
};

