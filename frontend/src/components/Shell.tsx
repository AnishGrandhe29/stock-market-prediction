'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useState } from 'react';
import { Activity, BarChart3, BookOpen, CandlestickChart, Moon, Sun } from 'lucide-react';
import { fmt, Quote, tone, useApi } from '@/lib/api';

const NAV = [
    { href: '/', label: 'Briefing', icon: Activity },
    { href: '/chart', label: 'Chart & Levels', icon: CandlestickChart },
    { href: '/performance', label: 'Performance', icon: BarChart3 },
    { href: '/methodology', label: 'Methodology', icon: BookOpen },
];

export default function Shell({ children }: { children: React.ReactNode }) {
    const path = usePathname();
    const [theme, setTheme] = useState<'dark' | 'light'>('dark');
    const { data: q } = useApi<Quote>('/api/quote', 60_000);

    useEffect(() => {
        try {
            const t = localStorage.getItem('theme') as 'dark' | 'light' | null;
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
                <div className="max-w-[1400px] mx-auto px-4 h-14 flex items-center gap-6">
                    <div className="flex items-center gap-2 font-semibold tracking-tight">
                        <span className="w-2 h-2 rounded-full bg-accent" /> NIFTY<span className="text-mute font-normal">Pre-Market</span>
                    </div>
                    <nav className="flex gap-1 overflow-x-auto">
                        {NAV.map(({ href, label, icon: Icon }) => {
                            const active = path === href;
                            return (
                                <Link key={href} href={href}
                                    className={`flex items-center gap-2 px-3 py-1.5 rounded-md text-sm whitespace-nowrap transition-colors ${active ? 'bg-raised text-ink' : 'text-mute hover:text-ink'}`}>
                                    <Icon size={15} /> {label}
                                </Link>
                            );
                        })}
                    </nav>
                    <div className="ml-auto flex items-center gap-4">
                        {q && (
                            <div className="hidden sm:flex items-baseline gap-2 num text-sm" title={q.source}>
                                <span className="text-mute text-xs">NIFTY 50</span>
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
            <main className="flex-1 max-w-[1400px] w-full mx-auto px-4 py-6">{children}</main>
            <footer className="border-t border-line text-xs text-mute py-4 px-4 text-center">
                Research project. Not investment advice. Forecasts are probabilistic and can be wrong; trade only what you can afford to lose.
            </footer>
        </div>
    );
}
