'use client';
import Link from 'next/link';
import { ReactNode, useCallback, useEffect, useId, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, ChevronDown, Info } from 'lucide-react';
import { GLOSSARY, TermKey } from '@/lib/glossary';

/* ------------------------------------------------------------------ hover card */

/** Rich explanation card on hover, keyboard focus or tap. Wraps a label; shows a dotted underline + i icon. */
export function HoverCard({ k, children, today, icon = true }: { k: TermKey; children?: ReactNode; today?: ReactNode; icon?: boolean }) {
    const g = GLOSSARY[k] as { term: string; short: string; body: string; read?: string };
    const [open, setOpen] = useState(false);
    const [side, setSide] = useState<'left' | 'center' | 'right'>('center');
    const ref = useRef<HTMLSpanElement>(null);
    const id = useId();
    const show = useCallback(() => {
        const r = ref.current?.getBoundingClientRect();
        if (r) setSide(r.left < 160 ? 'left' : window.innerWidth - r.right < 160 ? 'right' : 'center');
        setOpen(true);
    }, []);
    useEffect(() => {
        if (!open) return;
        const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false);
        const away = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
        window.addEventListener('keydown', esc);
        window.addEventListener('mousedown', away);
        return () => { window.removeEventListener('keydown', esc); window.removeEventListener('mousedown', away); };
    }, [open]);
    const pos = side === 'left' ? 'left-0' : side === 'right' ? 'right-0' : 'left-1/2 -translate-x-1/2';
    return (
        <span ref={ref} className="relative inline-flex" onMouseEnter={show} onMouseLeave={() => setOpen(false)}>
            <button type="button" aria-describedby={open ? id : undefined} aria-expanded={open}
                onFocus={show} onBlur={() => setOpen(false)} onClick={() => (open ? setOpen(false) : show())}
                className="inline-flex items-center gap-1 text-left cursor-help decoration-dotted decoration-mute/60 underline-offset-[5px] hover:underline focus-visible:underline">
                {children ?? g.term}
                {icon && <Info size={12} className="text-mute shrink-0" aria-hidden />}
            </button>
            {open && (
                <span className={`absolute top-full z-50 pt-2 ${pos}`}>
                    <span id={id} role="tooltip" className="block w-72 rounded-xl border border-line bg-panel p-4 text-left shadow-2xl normal-case tracking-normal font-normal">
                        <span className="block text-sm font-semibold text-ink">{g.term}</span>
                        <span className="block text-sm text-ink mt-1">{g.short}</span>
                        <span className="block text-xs text-mute mt-2 leading-relaxed">{g.body}</span>
                        {today && <span className="block text-xs mt-3 rounded-lg bg-accent/10 text-ink px-3 py-2 leading-relaxed"><b className="text-accent">Today: </b>{today}</span>}
                        {g.read && <span className="block text-xs text-mute mt-2 leading-relaxed">{g.read}</span>}
                        <Link href={`/methodology#term-${k}`} className="inline-flex items-center gap-1 text-xs text-accent mt-3 hover:underline">Learn more <ArrowRight size={11} /></Link>
                    </span>
                </span>
            )}
        </span>
    );
}

/** Legacy simple tooltip (kept for compatibility). */
export function InfoTip({ text }: { text: string }) {
    return (
        <span className="relative inline-flex group align-middle ml-1.5 normal-case">
            <button type="button" aria-label={text} className="text-mute hover:text-ink"><Info size={13} /></button>
            <span role="tooltip" className="pointer-events-none absolute left-1/2 -translate-x-1/2 top-full mt-2 z-20 w-56 rounded-lg border border-line bg-panel p-2.5 text-xs tracking-normal font-normal text-ink shadow-lg opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity">
                {text}
            </span>
        </span>
    );
}

/* ------------------------------------------------------------------ layout */

export function PageHeader({ eyebrow, title, sub, right }: { eyebrow?: string; title: ReactNode; sub?: ReactNode; right?: ReactNode }) {
    return (
        <div className="flex flex-wrap items-end justify-between gap-3 mb-5">
            <div className="min-w-0">
                {eyebrow && <div className="text-xs font-medium text-accent mb-1">{eyebrow}</div>}
                <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight">{title}</h1>
                {sub && <p className="text-sm text-mute mt-1.5 max-w-3xl">{sub}</p>}
            </div>
            {right && <div className="flex flex-wrap items-center gap-2">{right}</div>}
        </div>
    );
}

export function BackLink({ href, children }: { href: string; children: ReactNode }) {
    return (
        <Link href={href} className="inline-flex items-center gap-1.5 text-sm text-mute hover:text-ink mb-3">
            <ArrowLeft size={14} /> {children}
        </Link>
    );
}

export function MoreLink({ href, children }: { href: string; children: ReactNode }) {
    return (
        <Link href={href} className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline whitespace-nowrap">
            {children} <ArrowRight size={12} />
        </Link>
    );
}

/** Panel with a heading that can carry a hover card and a right-side action. */
export function Card({ title, term, right, children, className = '' }: { title?: ReactNode; term?: TermKey; right?: ReactNode; children: ReactNode; className?: string }) {
    return (
        <section className={`card p-5 ${className}`}>
            {(title || right) && (
                <header className="flex items-center justify-between gap-3 mb-4">
                    <h2 className="text-sm font-semibold text-ink">{term ? <HoverCard k={term}>{title}</HoverCard> : title}</h2>
                    {right}
                </header>
            )}
            {children}
        </section>
    );
}

/** Expand-in-place section. */
export function Disclosure({ title, summary, children, defaultOpen = false, term }: { title: ReactNode; summary?: ReactNode; children: ReactNode; defaultOpen?: boolean; term?: TermKey }) {
    const [open, setOpen] = useState(defaultOpen);
    const id = useId();
    return (
        <div className="border-t border-line/70 first:border-t-0">
            <div className="flex items-center gap-3 py-3">
                <button type="button" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}
                    className="flex-1 flex items-center justify-between gap-3 text-left min-w-0">
                    <span className="text-sm font-medium">{title}</span>
                    <span className="flex items-center gap-2 text-xs text-mute min-w-0">
                        {summary && <span className="truncate hidden sm:inline">{summary}</span>}
                        <ChevronDown size={16} className={`shrink-0 transition-transform ${open ? 'rotate-180' : ''}`} />
                    </span>
                </button>
                {term && <HoverCard k={term}><span className="sr-only">About this</span></HoverCard>}
            </div>
            {open && <div id={id} className="pb-4">{children}</div>}
        </div>
    );
}

/* ------------------------------------------------------------------ data bits */

export function Metric({ label, term, value, sub, tone = '', today, size = 'md' }: { label: string; term?: TermKey; value: ReactNode; sub?: ReactNode; tone?: string; today?: ReactNode; size?: 'md' | 'lg' }) {
    return (
        <div className="min-w-0">
            <div className="text-xs text-mute mb-1">{term ? <HoverCard k={term} today={today}>{label}</HoverCard> : label}</div>
            <div className={`num font-semibold leading-tight ${size === 'lg' ? 'text-3xl sm:text-4xl' : 'text-2xl'} ${tone}`}>{value}</div>
            {sub && <div className="text-xs text-mute mt-1.5">{sub}</div>}
        </div>
    );
}

export function Stat({ label, value, sub, tone = '' }: { label: string; value: ReactNode; sub?: ReactNode; tone?: string }) {
    return <Metric label={label} value={value} sub={sub} tone={tone} />;
}

export function Badge({ children, kind = 'neutral', size = 'sm' }: { children: ReactNode; kind?: 'up' | 'down' | 'warn' | 'neutral' | 'accent'; size?: 'sm' | 'lg' }) {
    const map = {
        up: 'bg-up/15 text-up', down: 'bg-down/15 text-down', warn: 'bg-warn/15 text-warn',
        neutral: 'bg-raised text-mute', accent: 'bg-accent/15 text-accent',
    };
    const sz = size === 'lg' ? 'px-3 py-1.5 text-sm rounded-lg' : 'px-2 py-0.5 text-xs rounded-md';
    return <span className={`inline-flex items-center gap-1.5 font-semibold ${sz} ${map[kind]}`}>{children}</span>;
}

export function Skeleton({ className = '' }: { className?: string }) {
    return <div className={`skeleton ${className}`} />;
}

export function ErrorBox({ message, retry }: { message: string; retry?: () => void }) {
    return (
        <div className="card p-6 border-down/40">
            <div className="font-semibold text-down mb-1">Could not load data</div>
            <p className="text-sm text-mute">{message}</p>
            <p className="text-xs text-mute mt-2">Make sure the backend is running: <code className="num">uvicorn api:app --app-dir backend --port 8000</code></p>
            {retry && <button onClick={retry} className="mt-3 px-3 py-1.5 rounded-md bg-raised text-sm hover:bg-line">Retry</button>}
        </div>
    );
}

/** Up/down probability bar with optional edge-bar markers (e.g. 44% / 56%). */
export function ProbBar({ pUp, edge, compact = false }: { pUp: number; edge?: number; compact?: boolean }) {
    return (
        <div>
            <div className={`relative ${compact ? 'h-2' : 'h-3'} rounded-full bg-down/30 overflow-hidden`}>
                <div className="absolute inset-y-0 left-0 bg-up" style={{ width: `${pUp * 100}%` }} />
                <div className="absolute inset-y-0 left-1/2 w-px bg-ink/60" />
                {edge && <>
                    <div className="absolute inset-y-0 w-0.5 bg-ink/80" style={{ left: `${edge * 100}%` }} title={`${(edge * 100).toFixed(0)}% edge bar`} />
                    <div className="absolute inset-y-0 w-0.5 bg-ink/80" style={{ left: `${(1 - edge) * 100}%` }} title={`${(edge * 100).toFixed(0)}% edge bar`} />
                </>}
            </div>
            {!compact && (
                <div className="flex justify-between text-xs num mt-1.5">
                    <span className="text-up">Up {(pUp * 100).toFixed(0)}%</span>
                    <span className="text-down">Down {((1 - pUp) * 100).toFixed(0)}%</span>
                </div>
            )}
        </div>
    );
}

/** Number line: previous close, predicted open with its likely range, and the likely day range. */
export function RangeStrip({ prev, open, openLo, openHi, dayLo, dayHi }: { prev: number; open: number; openLo: number; openHi: number; dayLo: number; dayHi: number }) {
    const lo = Math.min(prev, openLo, dayLo), hi = Math.max(prev, openHi, dayHi);
    const pad = (hi - lo) * 0.06;
    const a = lo - pad, b = hi + pad;
    const x = (v: number) => `${((v - a) / (b - a)) * 100}%`;
    const w = (v1: number, v2: number) => `${((v2 - v1) / (b - a)) * 100}%`;
    const f = (v: number) => Math.round(v).toLocaleString('en-IN');
    return (
        <div role="img" aria-label={`Previous close ${f(prev)}, predicted open ${f(open)}, likely open ${f(openLo)} to ${f(openHi)}, likely day range ${f(dayLo)} to ${f(dayHi)}`}>
            <div className="relative h-12">
                <div className="absolute top-1.5 h-2.5 rounded-full bg-warn/30" style={{ left: x(dayLo), width: w(dayLo, dayHi) }} />
                <div className="absolute top-6 h-2.5 rounded-full bg-accent/35" style={{ left: x(openLo), width: w(openLo, openHi) }} />
                <div className="absolute top-0 h-11 w-px bg-mute/70" style={{ left: x(prev) }} />
                <div className="absolute top-[19px] h-4 w-4 -ml-2 rounded-full bg-accent ring-2 ring-panel" style={{ left: x(open) }} />
            </div>
            <div className="relative h-4 text-[11px] num text-mute">
                <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: x(prev) }}>prev {f(prev)}</span>
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1 mt-1.5 text-[11px] text-mute">
                <span className="inline-flex items-center gap-1.5"><i className="w-2.5 h-2.5 rounded-full bg-accent inline-block" /> Predicted open</span>
                <span className="inline-flex items-center gap-1.5"><i className="w-3 h-2 rounded-full bg-accent/40 inline-block" /> Likely open</span>
                <span className="inline-flex items-center gap-1.5"><i className="w-3 h-2 rounded-full bg-warn/40 inline-block" /> Likely day range</span>
            </div>
        </div>
    );
}

/** Segmented control (range pickers etc.). */
export function Segmented<T extends string | number>({ value, options, onChange, label }: { value: T; options: { v: T; l: string }[]; onChange: (v: T) => void; label: string }) {
    return (
        <div role="group" aria-label={label} className="inline-flex bg-raised rounded-lg p-0.5">
            {options.map((o) => (
                <button key={String(o.v)} type="button" aria-pressed={value === o.v} onClick={() => onChange(o.v)}
                    className={`px-3 py-1 rounded-md text-sm transition-colors ${value === o.v ? 'bg-panel text-ink shadow-sm' : 'text-mute hover:text-ink'}`}>{o.l}</button>
            ))}
        </div>
    );
}
