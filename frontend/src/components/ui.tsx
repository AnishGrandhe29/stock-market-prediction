'use client';
import { ReactNode } from 'react';

export function Card({ title, right, children, className = '' }: { title?: string; right?: ReactNode; children: ReactNode; className?: string }) {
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
