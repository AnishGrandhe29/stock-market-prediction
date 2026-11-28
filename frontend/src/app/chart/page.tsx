'use client';
import { useEffect, useRef, useState } from 'react';
import { createChart, LineStyle } from 'lightweight-charts';
import { Candle, fmt, Forecast, useApi } from '@/lib/api';
import { TermKey } from '@/lib/glossary';
import { Card, ErrorBox, HoverCard, MoreLink, PageHeader, Segmented, Skeleton } from '@/components/ui';

type Layer = 'forecast' | 'pivots' | 'plan';
const RANGES = [{ v: 66, l: '3M' }, { v: 130, l: '6M' }, { v: 250, l: '1Y' }, { v: 750, l: '3Y' }];
const LAYERS: { id: Layer; label: string; term: TermKey }[] = [
    { id: 'forecast', label: 'Forecast', term: 'predictedOpen' },
    { id: 'pivots', label: 'Pivots', term: 'pivots' },
    { id: 'plan', label: 'Trade plan', term: 'tradePlan' },
];

type Lvl = { layer: Layer; name: string; price: number; color: string; style: LineStyle; term: TermKey };

function levelsFor(f: Forecast): Lvl[] {
    const L: Lvl[] = [
        { layer: 'forecast', name: 'Predicted open', price: f.predicted_open, color: '--accent', style: LineStyle.Solid, term: 'predictedOpen' },
        { layer: 'forecast', name: 'Likely high', price: f.range.exp_high, color: '--warn', style: LineStyle.Dashed, term: 'likelyHighLow' },
        { layer: 'forecast', name: 'Likely low', price: f.range.exp_low, color: '--warn', style: LineStyle.Dashed, term: 'likelyHighLow' },
        { layer: 'pivots', name: 'R2', price: f.levels.R2, color: '--down', style: LineStyle.Dotted, term: 'resistance' },
        { layer: 'pivots', name: 'R1', price: f.levels.R1, color: '--down', style: LineStyle.Dotted, term: 'resistance' },
        { layer: 'pivots', name: 'Pivot', price: f.levels.P, color: '--mute', style: LineStyle.Dotted, term: 'pivots' },
        { layer: 'pivots', name: 'S1', price: f.levels.S1, color: '--up', style: LineStyle.Dotted, term: 'support' },
        { layer: 'pivots', name: 'S2', price: f.levels.S2, color: '--up', style: LineStyle.Dotted, term: 'support' },
    ];
    if (f.plan.stop) L.push({ layer: 'plan', name: 'Stop', price: f.plan.stop, color: '--down', style: LineStyle.Solid, term: 'stop' });
    if (f.plan.target_1) L.push({ layer: 'plan', name: 'Target 1', price: f.plan.target_1, color: '--up', style: LineStyle.Solid, term: 'targets' });
    if (f.plan.target_2) L.push({ layer: 'plan', name: 'Target 2', price: f.plan.target_2, color: '--up', style: LineStyle.Solid, term: 'targets' });
    return L;
}

export default function ChartPage() {
    const [days, setDays] = useState(66);
    const [on, setOn] = useState<Record<Layer, boolean>>({ forecast: true, pivots: true, plan: true });
    const { data: candles, error } = useApi<Candle[]>(`/api/candles?days=${days}`);
    const { data: f } = useApi<Forecast>('/api/forecast');
    const el = useRef<HTMLDivElement>(null);
    const levels = f ? levelsFor(f) : [];
    const hasPlan = levels.some((l) => l.layer === 'plan');

    useEffect(() => {
        if (!el.current || !candles) return;
        const css = getComputedStyle(document.documentElement);
        const c = (v: string) => `rgb(${css.getPropertyValue(v).trim().split(' ').join(',')})`;
        const height = window.innerWidth < 640 ? 360 : 540;
        const ch = createChart(el.current, {
            height,
            layout: { background: { color: 'transparent' }, textColor: c('--mute'), fontFamily: 'Inter' },
            grid: { vertLines: { color: c('--line') }, horzLines: { color: c('--line') } },
            rightPriceScale: { borderColor: c('--line') },
            timeScale: { borderColor: c('--line') },
            crosshair: { mode: 0 },
        });
        const s = ch.addCandlestickSeries({
            upColor: c('--up'), downColor: c('--down'), borderUpColor: c('--up'), borderDownColor: c('--down'),
            wickUpColor: c('--up'), wickDownColor: c('--down'),
        });
        s.setData(candles as any);
        for (const l of levels) {
            if (!on[l.layer]) continue;
            s.createPriceLine({ price: l.price, title: l.name, color: c(l.color), lineStyle: l.style, lineWidth: 1, axisLabelVisible: true });
        }
        ch.timeScale().fitContent();
        const onResize = () => el.current && ch.applyOptions({ width: el.current.clientWidth });
        onResize();
        window.addEventListener('resize', onResize);
        return () => { window.removeEventListener('resize', onResize); ch.remove(); };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [candles, f, on]);

    if (error) return <ErrorBox message={error} />;
    const last = candles?.[candles.length - 1]?.close;

    return (
        <div>
            <PageHeader eyebrow="NIFTY 50 · daily" title="Chart & levels"
                sub={f && <>Overlays for {fmt.date(f.target_date)}. Toggle layers to keep the chart readable.</>}
                right={<Segmented label="Time range" value={days} options={RANGES} onChange={setDays} />} />

            <div className="flex flex-wrap items-center gap-2 mb-4" role="group" aria-label="Chart layers">
                {LAYERS.map((ly) => {
                    const disabled = ly.id === 'plan' && !hasPlan;
                    const active = on[ly.id] && !disabled;
                    return (
                        <span key={ly.id} className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm ${active ? 'border-accent/50 bg-accent/10' : 'border-line'} ${disabled ? 'opacity-50' : ''}`}>
                            <button type="button" aria-pressed={active} disabled={disabled} onClick={() => setOn({ ...on, [ly.id]: !on[ly.id] })}
                                className="inline-flex items-center gap-2">
                                <span className={`w-3 h-3 rounded-sm border ${active ? 'bg-accent border-accent' : 'border-mute'}`} />
                                {ly.label}{disabled && ' (no trade today)'}
                            </button>
                            <HoverCard k={ly.term}><span className="sr-only">About {ly.label}</span></HoverCard>
                        </span>
                    );
                })}
            </div>

            <div className="grid gap-5 lg:grid-cols-12">
                <Card className="p-2 lg:col-span-9">
                    {!candles ? <Skeleton className="h-[540px]" /> : <div ref={el} />}
                </Card>

                <Card title="On the chart" className="lg:col-span-3" right={<MoreLink href="/">Briefing</MoreLink>}>
                    {!f ? <Skeleton className="h-60" /> : (
                        <>
                            <ul className="space-y-1">
                                {[...levels].sort((a, b) => b.price - a.price).map((l) => (
                                    <li key={l.name} className={`flex items-center justify-between gap-2 text-sm py-1 ${on[l.layer] ? '' : 'opacity-40'}`}>
                                        <span className="flex items-center gap-2 min-w-0">
                                            <span className="w-3 h-0.5 shrink-0" style={{ background: `rgb(var(${l.color}))` }} />
                                            <HoverCard k={l.term} icon={false}>{l.name}</HoverCard>
                                        </span>
                                        <span className="num">{fmt.pts(l.price)}</span>
                                    </li>
                                ))}
                            </ul>
                            {last != null && (
                                <p className="text-xs text-mute mt-4 pt-3 border-t border-line/70">
                                    Last close <span className="num text-ink">{fmt.pts(last, 2)}</span>. Solid lines are today’s forecast and plan; dotted lines are pivot levels from the previous session.
                                </p>
                            )}
                        </>
                    )}
                </Card>
            </div>
        </div>
    );
}
