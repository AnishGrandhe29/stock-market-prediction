'use client';
import { ReactNode } from 'react';
import { Info } from 'lucide-react';

export function Card({ title, right, children, className = '' }: { title?: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
    return (
        <section className={`card p-5 ${className}`}>
            {(title || right) && (
                <header className="flex items-center justify-between mb-4">
                    <h2 className="label">{title}</h2>
                    {right}
                </header>
            )}
            {children}
        </section>
    );
}

export function Stat({ label, value, sub, tone = '' }: { label: string; value: ReactNode; sub?: ReactNode; tone?: string }) {
    return (
        <div>
            <div className="label mb-1">{label}</div>
            <div className={`num text-2xl font-semibold ${tone}`}>{value}</div>
            {sub && <div className="text-xs text-mute mt-1">{sub}</div>}
        </div>
    );
}

export function Badge({ children, kind = 'neutral' }: { children: ReactNode; kind?: 'up' | 'down' | 'warn' | 'neutral' | 'accent' }) {
    const map = {
        up: 'bg-up/15 text-up', down: 'bg-down/15 text-down', warn: 'bg-warn/15 text-warn',
        neutral: 'bg-raised text-mute', accent: 'bg-accent/15 text-accent',
    };
    return <span className={`inline-flex items-center px-2 py-0.5 rounded-md text-xs font-semibold ${map[kind]}`}>{children}</span>;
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

/** Horizontal probability bar centred on 50%. */
export function ProbBar({ pUp }: { pUp: number }) {
    return (
        <div>
            <div className="relative h-3 rounded-full bg-down/30 overflow-hidden">
                <div className="absolute inset-y-0 left-0 bg-up" style={{ width: `${pUp * 100}%` }} />
                <div className="absolute inset-y-0 left-1/2 w-px bg-ink/60" />
            </div>
            <div className="flex justify-between text-xs num mt-1.5">
                <span className="text-up">Up {(pUp * 100).toFixed(0)}%</span>
                <span className="text-down">Down {((1 - pUp) * 100).toFixed(0)}%</span>
            </div>
        </div>
    );
}

/** Small info icon that explains a term on hover or keyboard focus. */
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

/** Number line: previous close, predicted open with its 80% interval, and the likely day range. */
export function RangeStrip({ prev, open, openLo, openHi, dayLo, dayHi }: { prev: number; open: number; openLo: number; openHi: number; dayLo: number; dayHi: number }) {
    const lo = Math.min(prev, openLo, dayLo), hi = Math.max(prev, openHi, dayHi);
    const pad = (hi - lo) * 0.08;
    const a = lo - pad, b = hi + pad;
    const x = (v: number) => `${((v - a) / (b - a)) * 100}%`;
    const w = (v1: number, v2: number) => `${((v2 - v1) / (b - a)) * 100}%`;
    const f = (v: number) => Math.round(v).toLocaleString('en-IN');
    return (
        <div className="mt-5" role="img" aria-label={`Previous close ${f(prev)}, predicted open ${f(open)}, 80 percent interval ${f(openLo)} to ${f(openHi)}, likely day range ${f(dayLo)} to ${f(dayHi)}`}>
            <div className="relative h-14">
                <div className="absolute top-2 h-3 rounded-full bg-warn/25" style={{ left: x(dayLo), width: w(dayLo, dayHi) }} title="Likely day range" />
                <div className="absolute top-6 h-3 rounded-full bg-accent/30" style={{ left: x(openLo), width: w(openLo, openHi) }} title="80% open interval" />
                <div className="absolute top-1 h-12 w-px bg-mute" style={{ left: x(prev) }} />
                <div className="absolute top-[22px] h-5 w-5 -ml-2.5 rounded-full bg-accent border-2 border-panel" style={{ left: x(open) }} />
            </div>
            <div className="relative h-4 text-[10px] num text-mute">
                <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: x(prev) }}>prev close {f(prev)}</span>
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1 mt-2 text-[11px] text-mute">
                <span className="inline-flex items-center gap-1.5"><i className="w-2.5 h-2.5 rounded-full bg-accent inline-block" /> Predicted open</span>
                <span className="inline-flex items-center gap-1.5"><i className="w-3 h-2 rounded-full bg-accent/40 inline-block" /> 80% open interval</span>
                <span className="inline-flex items-center gap-1.5"><i className="w-3 h-2 rounded-full bg-warn/40 inline-block" /> Likely day range</span>
            </div>
        </div>
    );
}
