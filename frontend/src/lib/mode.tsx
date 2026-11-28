'use client';
import { createContext, ReactNode, useContext, useEffect, useState } from 'react';

export type Mode = 'simple' | 'detailed';
const Ctx = createContext<{ mode: Mode; setMode: (m: Mode) => void }>({ mode: 'simple', setMode: () => {} });

/** Simple (plain-language, presentation-friendly) vs Detailed (full trader view). Remembered per browser; ?mode= overrides. */
export function ModeProvider({ children }: { children: ReactNode }) {
    const [mode, setMode] = useState<Mode>('simple');
    useEffect(() => {
        try {
            const q = new URLSearchParams(window.location.search).get('mode');
            const m = (q === 'simple' || q === 'detailed' ? q : localStorage.getItem('mode')) as Mode | null;
            if (m) setMode(m);
        } catch {}
    }, []);
    useEffect(() => {
        try { localStorage.setItem('mode', mode); } catch {}
    }, [mode]);
    return <Ctx.Provider value={{ mode, setMode }}>{children}</Ctx.Provider>;
}

export const useMode = () => useContext(Ctx);
