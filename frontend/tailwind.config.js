/** @type {import('tailwindcss').Config} */
module.exports = {
    content: ['./src/**/*.{js,ts,jsx,tsx,mdx}'],
    theme: {
        extend: {
            colors: {
                bg: 'rgb(var(--bg) / <alpha-value>)',
                panel: 'rgb(var(--panel) / <alpha-value>)',
                raised: 'rgb(var(--raised) / <alpha-value>)',
                line: 'rgb(var(--line) / <alpha-value>)',
                ink: 'rgb(var(--ink) / <alpha-value>)',
                mute: 'rgb(var(--mute) / <alpha-value>)',
                up: 'rgb(var(--up) / <alpha-value>)',
                down: 'rgb(var(--down) / <alpha-value>)',
                warn: 'rgb(var(--warn) / <alpha-value>)',
                accent: 'rgb(var(--accent) / <alpha-value>)',
            },
            fontFamily: {
                sans: ['Inter', 'system-ui', 'sans-serif'],
                mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
            },
        },
    },
    plugins: [],
};
