/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        /* Exact Clinical Dark Mode Analytics Terminal (pin/350577152266452519)
           Pure neutral obsidian / matte charcoal — zero blue-navy tint */
        canvas: '#09090B',
        surface: '#111113',
        elevated: '#1C1C1F',
        track: '#0D0D0F',
        hairline: '#232326',
        borderStrong: '#2E2E32',
        marine: '#27272A',
        ink: '#FAFAFA',
        inkMuted: '#8B8B94',
        accent: {
          blue: '#FAFAFA',       /* Monochrome primary action (matches Pin 1) */
          blueHover: '#E4E4E7',
          teal: '#A1A1AA',       /* Secondary silver series */
          hemlock: '#71717A',    /* Tertiary zinc series */
        },
        status: {
          safe: '#22C55E',
          warn: '#F59E0B',
          gold: '#EAB308',
          fraud: '#EF4444',
          fraudBright: '#EF4444',
        },
      },
      fontFamily: {
        display: ['"Plus Jakarta Sans"', 'system-ui', 'sans-serif'],
        sans: ['"IBM Plex Sans"', 'system-ui', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
}
