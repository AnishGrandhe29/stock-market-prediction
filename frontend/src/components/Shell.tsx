'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useState } from 'react';
import { Activity, BarChart3, BookOpen, CandlestickChart, Moon, Sun } from 'lucide-react';
import { fmt, Quote, tone, useApi } from '@/lib/api';
import { useMode } from '@/lib/mode';

const NAV = [
    { href: '/', label: 'Briefing', icon: Activity },
    { href: '/chart', label: 'Chart & Levels', icon: CandlestickChart },
    { href: '/performance', label: 'Performance', icon: BarChart3 },
    { href: '/methodology', label: 'How it works', icon: BookOpen },
];

export default function Shell({ children }: { children: React.ReactNode }) {
    const path = usePathname();
    const [theme, setTheme] = useState<'dark' | 'light'>('dark');
    const { data: q } = useApi<Quote>('/api/quote', 60_000);
    const { mode, setMode } = useMode();

    useEffect(() => {
        try {
            const q = new URLSearchParams(window.location.search).get('theme');
            const t = (q === 'light' || q === 'dark' ? q : localStorage.getItem('theme')) as 'dark' | 'light' | null;
            if (t) setTheme(t);
        } catch {}
    }, []);
    useEffect(() => {
        document.documentElement.dataset.theme = theme;
        try { localStorage.setItem('theme', theme); } catch {}
    }, [theme]);

    return (
        <div className="min-h-screen flex flex-col">
            <header className="sticky top-0 z-30 border-b border-line bg-bg/90 backdrop-blur">
                <div className="max-w-[1400px] mx-auto px-3 sm:px-4 h-14 flex items-center gap-2 sm:gap-6">
                    <div className="flex items-center gap-2 font-semibold tracking-tight shrink-0">
                        <span className="w-2 h-2 rounded-full bg-accent" /> NIFTY<span className="text-mute font-normal hidden md:inline">Pre-Market</span>
                    </div>
                    <nav aria-label="Primary" className="flex gap-1 overflow-x-auto min-w-0 flex-1 [scrollbar-width:none]">
                        {NAV.map(({ href, label, icon: Icon }) => {
                            const active = path === href;
                            return (
                                <Link key={href} href={href}
                                    aria-current={active ? 'page' : undefined}
                                    className={`flex items-center gap-2 px-2.5 sm:px-3 py-1.5 rounded-md text-sm whitespace-nowrap transition-colors ${active ? 'bg-raised text-ink' : 'text-mute hover:text-ink'}`}>
                                    <Icon size={15} /> <span className={active ? '' : 'hidden sm:inline'}>{label}</span>
                                </Link>
                            );
                        })}
                    </nav>
                    <div className="ml-auto flex items-center gap-2 sm:gap-4 shrink-0">
                        <div role="group" aria-label="View mode" className="inline-flex bg-raised rounded-lg p-0.5 text-xs sm:text-sm">
                            {(['simple', 'detailed'] as const).map((m) => (
                                <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}
                                    className={`px-2.5 sm:px-3 py-1 rounded-md capitalize transition-colors ${mode === m ? 'bg-panel text-ink shadow-sm' : 'text-mute hover:text-ink'}`}>{m}</button>
                            ))}
                        </div>
                        {q && (
                            <div className="hidden md:flex items-baseline gap-1.5 sm:gap-2 num text-xs sm:text-sm" title={q.source}>
                                <span className="text-mute text-xs hidden sm:inline">NIFTY 50</span>
                                <span className="font-semibold">{fmt.pts(q.price, 2)}</span>
                                <span className={tone(q.change_pct)}>{fmt.pct(q.change_pct)}</span>
                            </div>
                        )}
                        <button aria-label="Toggle theme" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
                            className="p-2 rounded-md text-mute hover:text-ink hover:bg-raised">
                            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
                        </button>
                    </div>
                </div>
            </header>
            <main className="flex-1 min-w-0 max-w-[1400px] w-full mx-auto px-3 sm:px-4 py-5 sm:py-6">{children}</main>
            <footer className="border-t border-line text-xs text-mute py-4 px-4 text-center">
                Research project. Not investment advice. Forecasts are probabilistic and can be wrong; trade only what you can afford to lose.
            </footer>
        </div>
    );
}
