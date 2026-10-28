'use client';
import { useEffect, useRef, useState } from 'react';
import { createChart, IChartApi, LineStyle } from 'lightweight-charts';
import { Candle, fmt, Forecast, useApi } from '@/lib/api';
import { Card, ErrorBox, Skeleton } from '@/components/ui';

const RANGES = [{ l: '3M', d: 66 }, { l: '6M', d: 130 }, { l: '1Y', d: 250 }, { l: '3Y', d: 750 }];

export default function ChartPage() {
    const [days, setDays] = useState(66);
    const [overlay, setOverlay] = useState(true);
    const { data: candles, error } = useApi<Candle[]>(`/api/candles?days=${days}`);
    const { data: f } = useApi<Forecast>('/api/forecast');
    const el = useRef<HTMLDivElement>(null);
    const chart = useRef<IChartApi | null>(null);

    useEffect(() => {
        if (!el.current || !candles) return;
        const css = getComputedStyle(document.documentElement);
        const c = (v: string) => `rgb(${css.getPropertyValue(v).trim().split(' ').join(',')})`;
        const ch = createChart(el.current, {
            height: 560,
            layout: { background: { color: 'transparent' }, textColor: c('--mute'), fontFamily: 'Inter' },
            grid: { vertLines: { color: c('--line') }, horzLines: { color: c('--line') } },
            rightPriceScale: { borderColor: c('--line') },
            timeScale: { borderColor: c('--line') },
            crosshair: { mode: 0 },
        });
        chart.current = ch;
        const s = ch.addCandlestickSeries({
            upColor: c('--up'), downColor: c('--down'), borderUpColor: c('--up'), borderDownColor: c('--down'),
            wickUpColor: c('--up'), wickDownColor: c('--down'),
        });
        s.setData(candles as any);
        if (overlay && f) {
            const line = (price: number, title: string, color: string, style = LineStyle.Dashed) =>
                s.createPriceLine({ price, title, color, lineStyle: style, lineWidth: 1, axisLabelVisible: true });
            line(f.predicted_open, 'Pred. open', c('--accent'), LineStyle.Solid);
            line(f.range.exp_high, 'Likely high', c('--warn'));
            line(f.range.exp_low, 'Likely low', c('--warn'));
            line(f.levels.R1, 'R1', c('--down'), LineStyle.Dotted);
            line(f.levels.R2, 'R2', c('--down'), LineStyle.Dotted);
            line(f.levels.P, 'Pivot', c('--mute'), LineStyle.Dotted);
            line(f.levels.S1, 'S1', c('--up'), LineStyle.Dotted);
            line(f.levels.S2, 'S2', c('--up'), LineStyle.Dotted);
            if (f.plan.stop) line(f.plan.stop, 'Stop', c('--down'), LineStyle.Solid);
            if (f.plan.target_1) line(f.plan.target_1, 'T1', c('--up'), LineStyle.Solid);
        }
        ch.timeScale().fitContent();
        const onResize = () => el.current && ch.applyOptions({ width: el.current.clientWidth });
        onResize();
        window.addEventListener('resize', onResize);
        return () => { window.removeEventListener('resize', onResize); ch.remove(); };
    }, [candles, f, overlay]);

    if (error) return <ErrorBox message={error} />;
    return (
        <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                    <div className="label">NIFTY 50 daily</div>
                    <h1 className="text-2xl font-semibold">Chart & forecast levels</h1>
                </div>
                <div className="flex items-center gap-3">
                    <label className="flex items-center gap-2 text-sm text-mute cursor-pointer">
                        <input type="checkbox" checked={overlay} onChange={(e) => setOverlay(e.target.checked)} /> Forecast overlay
                    </label>
                    <div className="flex bg-raised rounded-md p-0.5">
                        {RANGES.map((r) => (
                            <button key={r.l} onClick={() => setDays(r.d)}
                                className={`px-3 py-1 rounded text-sm ${days === r.d ? 'bg-panel text-ink' : 'text-mute hover:text-ink'}`}>{r.l}</button>
                        ))}
                    </div>
                </div>
            </div>
            <Card className="p-2">
                {!candles ? <Skeleton className="h-[560px]" /> : <div ref={el} />}
            </Card>
            {f && (
                <p className="text-xs text-mute">
                    Overlay for {fmt.date(f.target_date)}: predicted open {fmt.pts(f.predicted_open)}, likely range {fmt.pts(f.range.exp_low)}–{fmt.pts(f.range.exp_high)}.
                    Pivots come from the previous session’s high, low and close.
                </p>
            )}
        </div>
    );
}
