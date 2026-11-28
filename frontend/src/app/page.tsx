'use client';
import { useState } from 'react';
import { AlertTriangle, Newspaper, RefreshCw, ShieldCheck } from 'lucide-react';
import { fmt, Forecast, News, PostOpen, tone, useApi } from '@/lib/api';
import { useMode } from '@/lib/mode';
import { SimpleBriefing } from '@/components/simple';
import { Badge, Card, Disclosure, ErrorBox, HoverCard, Metric, MoreLink, PageHeader, ProbBar, RangeStrip, Skeleton } from '@/components/ui';

const regimeKind = (l: string) => (l === 'Uptrend' ? 'up' : l === 'Downtrend' || l.startsWith('High') ? 'down' : 'warn');
const time = (iso: string) => new Date(iso).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });

export default function Briefing() {
    const { mode } = useMode();
    return mode === 'simple' ? <SimpleBriefing /> : <DetailedBriefing />;
}

function DetailedBriefing() {
    const { data: f, error, loading, reload } = useApi<Forecast>('/api/forecast', 5 * 60_000);
    if (error && !f) return <ErrorBox message={error} retry={reload} />;
    if (loading || !f) return (
        <div className="grid gap-5 lg:grid-cols-12">
            <Skeleton className="h-72 lg:col-span-8" /><Skeleton className="h-72 lg:col-span-4" />
            <Skeleton className="h-40 lg:col-span-8" /><Skeleton className="h-40 lg:col-span-4" />
        </div>
    );

    return (
        <div>
            <PageHeader
                eyebrow="Pre-market briefing"
                title={fmt.date(f.target_date)}
                sub={<>Data through the {fmt.date(f.as_of)} close · updated {time(f.generated_at)} · refreshes every 5 min</>}
                right={<>
                    <Badge kind={regimeKind(f.regime.label) as any}><HoverCard k="regime" today={f.regime.note} icon={false}>{f.regime.label}</HoverCard></Badge>
                    {f.vix.level != null && (
                        <Badge kind="neutral">
                            <HoverCard k="indiaVix" icon={false} today={`${f.vix.level.toFixed(1)}${f.vix.z != null ? `, ${f.vix.z > 1 ? 'well above' : f.vix.z < -1 ? 'well below' : 'close to'} its 60-day normal (z ${f.vix.z.toFixed(1)})` : ''}.`}>
                                India VIX {f.vix.level.toFixed(1)}
                            </HoverCard>
                        </Badge>
                    )}
                    <button onClick={reload} aria-label="Refresh forecast" className="p-2 rounded-md text-mute hover:text-ink hover:bg-raised"><RefreshCw size={15} /></button>
                </>}
            />

            <div className="grid gap-5 lg:grid-cols-12 items-start">
                <div className="lg:col-span-8 space-y-5">
                    <Hero f={f} />
                    <TradePlan f={f} />
                </div>
                <div className="lg:col-span-4 space-y-5">
                    <Levels f={f} />
                    <PostOpenPanel f={f} />
                </div>
            </div>

            <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3 mt-5">
                <WhyCard f={f} />
                <MarketsCard f={f} />
                <NewsCard />
            </div>
        </div>
    );
}

/* ----------------------------------------------------------------- hero */

function Hero({ f }: { f: Forecast }) {
    const d = f.direction, p = f.plan;
    const trade = p.side != null;
    const gapUp = f.gap.pct > 0.0012, gapDown = f.gap.pct < -0.0012;
    const clears = d.confidence >= d.edge_threshold;
    const headline = trade
        ? `${p.side === 'LONG' ? 'Long' : 'Short'} bias: ${(p.confidence * 100).toFixed(0)}% confidence, open expected near ${fmt.pts(f.predicted_open)}.`
        : `Expect ${gapUp ? 'a gap-up' : gapDown ? 'a gap-down' : 'a flat open'} near ${fmt.pts(f.predicted_open)}. Direction is too uncertain to trade.`;
    return (
        <section className="card p-5 sm:p-6" aria-label="Today's call">
            <div className="flex flex-wrap items-center gap-3">
                <Badge size="lg" kind={!trade ? 'warn' : p.side === 'LONG' ? 'up' : 'down'}>
                    <HoverCard k={trade ? 'tradePlan' : 'noTrade'} icon={false} today={p.reason}>{p.action}</HoverCard>
                </Badge>
                <p className="text-base sm:text-lg font-medium min-w-0">{headline}</p>
            </div>

            <div className="grid gap-6 sm:grid-cols-3 mt-6">
                <Metric size="lg" label="Predicted open" term="predictedOpen"
                    today={`${fmt.signed(f.gap.pts, 0)} points from the ${fmt.pts(f.prev_close)} close.`}
                    value={fmt.pts(f.predicted_open)}
                    sub={<>
                        <span className={`num font-medium ${tone(f.gap.pts)}`}>{fmt.signed(f.gap.pts, 0)} ({fmt.pct(f.gap.pct)}) · {f.gap.bucket}</span>
                        <span className="block mt-1"><HoverCard k="likelyOpenRange" today={`The open should land between ${fmt.pts(f.gap.lo_open)} and ${fmt.pts(f.gap.hi_open)}.`}>Likely</HoverCard> <span className="num">{fmt.pts(f.gap.lo_open)}–{fmt.pts(f.gap.hi_open)}</span></span>
                    </>} />
                <div className="min-w-0">
                    <div className="text-xs text-mute mb-1">
                        <HoverCard k="dayDirection" today={`${(d.p_up * 100).toFixed(0)}% up vs ${((1 - d.p_up) * 100).toFixed(0)}% down. ${clears ? 'That clears' : 'That is below'} the ${(d.edge_threshold * 100).toFixed(0)}% edge bar.`}>Day direction</HoverCard>
                    </div>
                    <div className={`text-3xl sm:text-4xl font-semibold leading-tight ${d.p_up >= 0.5 ? 'text-up' : 'text-down'}`}>
                        {d.label} <span className="num text-xl text-mute font-normal">{(d.confidence * 100).toFixed(0)}%</span>
                    </div>
                    <div className="mt-2.5"><ProbBar pUp={d.p_up} edge={d.edge_threshold} compact /></div>
                    <div className="text-xs text-mute mt-2 space-y-1">
                        <div><HoverCard k="edgeBar">{clears ? 'Clears edge bar' : 'Below edge bar'}</HoverCard></div>
                        {d.hist_accuracy_at_confidence != null && (
                            <div><HoverCard k="hitRate" today={`Past calls at this confidence were right ${(d.hist_accuracy_at_confidence * 100).toFixed(0)}% of the time.`}>Hit-rate</HoverCard> <span className="num text-ink">{(d.hist_accuracy_at_confidence * 100).toFixed(0)}%</span></div>
                        )}
                    </div>
                </div>
                <Metric size="lg" label="Expected range" term="expectedRange"
                    today={`About ${fmt.pts(f.range.pts)} points (${fmt.pct(f.range.pct, 2, false)}) between high and low.`}
                    value={<>{fmt.pts(f.range.pts)} <span className="text-base text-mute font-normal">pts</span></>}
                    sub={<span className="block"><HoverCard k="likelyHighLow">High / low</HoverCard> <span className="num text-up">{fmt.pts(f.range.exp_high)}</span> <span className="text-mute">/</span> <span className="num text-down">{fmt.pts(f.range.exp_low)}</span></span>} />
            </div>

            <div className="mt-6 pt-5 border-t border-line/70">
                <RangeStrip prev={f.prev_close} open={f.predicted_open} openLo={f.gap.lo_open} openHi={f.gap.hi_open} dayLo={f.range.exp_low} dayHi={f.range.exp_high} />
            </div>
        </section>
    );
}

/* ----------------------------------------------------------------- levels */

function Levels({ f }: { f: Forecast }) {
    const rows = [
        { label: 'R3', v: f.levels.R3, kind: 'res' }, { label: 'R2', v: f.levels.R2, kind: 'res' }, { label: 'R1', v: f.levels.R1, kind: 'res' },
        { label: 'Likely high', v: f.range.exp_high, kind: 'rng' }, { label: 'Predicted open', v: f.predicted_open, kind: 'open' },
        { label: 'Prev close', v: f.prev_close, kind: 'prev' }, { label: 'Pivot', v: f.levels.P, kind: 'piv' },
        { label: 'Likely low', v: f.range.exp_low, kind: 'rng' },
        { label: 'S1', v: f.levels.S1, kind: 'sup' }, { label: 'S2', v: f.levels.S2, kind: 'sup' }, { label: 'S3', v: f.levels.S3, kind: 'sup' },
    ].sort((a, b) => b.v - a.v);
    const color = (k: string) => (k === 'res' ? 'text-down' : k === 'sup' ? 'text-up' : k === 'open' ? 'text-accent' : k === 'rng' ? 'text-warn' : 'text-ink');
    const reach = f.range.pts / 2;
    return (
        <Card title="Key levels" term="pivots" right={<MoreLink href="/chart">On chart</MoreLink>}>
            <ul className="text-sm">
                {rows.map((r) => {
                    const dist = r.v - f.predicted_open;
                    const far = r.kind !== 'open' && Math.abs(dist) > reach * 1.05;
                    return (
                        <li key={r.label} className={`flex items-center justify-between py-1.5 px-2 -mx-2 rounded-md ${r.kind === 'open' ? 'bg-accent/10' : ''} ${far ? 'opacity-55' : ''}`}>
                            <span className={`${color(r.kind)} ${r.kind === 'open' ? 'font-medium' : ''}`}>{r.label}</span>
                            <span className="flex items-baseline gap-3">
                                <span className="num text-xs text-mute w-12 text-right">{r.kind === 'open' ? '' : fmt.signed(dist)}</span>
                                <span className="num w-16 text-right">{fmt.pts(r.v)}</span>
                            </span>
                        </li>
                    );
                })}
            </ul>
            <div className="mt-4 pt-3 border-t border-line/70 flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-mute">
                <HoverCard k="resistance">Resistance</HoverCard>
                <HoverCard k="support">Support</HoverCard>
                <HoverCard k="distance" today={`Faded rows are beyond today’s likely reach of about ±${fmt.pts(reach)} points from the open.`}>Distance</HoverCard>
            </div>
        </Card>
    );
}

/* ----------------------------------------------------------------- trade plan */

function TradePlan({ f }: { f: Forecast }) {
    const p = f.plan;
    const [capital, setCapital] = useState(500000);
    const [riskPct, setRiskPct] = useState(1);
    const none = p.side == null;
    const entry = p.entry_zone ? (p.entry_zone[0] + p.entry_zone[1]) / 2 : 0;
    const stopDist = p.stop ? Math.abs(entry - p.stop) : 0;
    const qty = stopDist > 0 ? Math.floor((capital * riskPct / 100) / stopDist) : 0;
    const d = f.direction;
    return (
        <Card title="Trade plan" term="tradePlan"
            right={<Badge kind={none ? 'warn' : p.side === 'LONG' ? 'up' : 'down'}>{p.action}</Badge>}>
            <div className="flex gap-3 items-start">
                {none ? <AlertTriangle className="text-warn shrink-0 mt-0.5" size={18} /> : <ShieldCheck className="text-accent shrink-0 mt-0.5" size={18} />}
                <p className="text-sm">
                    {none
                        ? <>Confidence <b className="num">{(d.confidence * 100).toFixed(0)}%</b> is under the <b className="num">{(d.edge_threshold * 100).toFixed(0)}%</b> edge bar, so no trade is suggested. Let the open show its hand first.</>
                        : p.reason}
                </p>
            </div>

            {!none && p.entry_zone && (
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 mt-5">
                    <Metric label="Entry zone" term="entryZone" value={<span className="text-lg">{fmt.pts(p.entry_zone[0])}–{fmt.pts(p.entry_zone[1])}</span>} />
                    <Metric label="Stop" term="stop" value={fmt.pts(p.stop!)} tone="text-down" />
                    <Metric label="Target 1" term="targets" value={fmt.pts(p.target_1!)} tone="text-up" />
                    <Metric label="Target 2" term="targets" value={fmt.pts(p.target_2!)} tone="text-up" />
                    <Metric label="Risk : reward" term="riskReward" value={p.risk_reward_t1!.toFixed(2)} />
                </div>
            )}

            <div className="mt-4">
                {none ? (
                    <Disclosure title="What to watch at the open" summary="3 scenarios">
                        <div className="grid sm:grid-cols-3 gap-3 text-sm">
                            <Scenario tone="text-up" head={`Opens above ${fmt.pts(f.range.exp_high)}`} body={`Stronger than expected. Watch R1 ${fmt.pts(f.levels.R1)}: holding above favours continuation, rejection favours a fade.`} />
                            <Scenario tone="text-ink" head={`Opens ${fmt.pts(f.range.exp_low)}–${fmt.pts(f.range.exp_high)}`} body={`In line with the forecast. Expect two-way trade around pivot ${fmt.pts(f.levels.P)}; no edge to force a position.`} />
                            <Scenario tone="text-down" head={`Opens below ${fmt.pts(f.range.exp_low)}`} body={`Weaker than expected. S1 ${fmt.pts(f.levels.S1)} is first support; a break below exposes S2 ${fmt.pts(f.levels.S2)}.`} />
                        </div>
                    </Disclosure>
                ) : (
                    <Disclosure title="Position size calculator" summary={`${qty.toLocaleString('en-IN')} units at ${riskPct}% risk`} term="positionSize" defaultOpen>
                        <div className="grid sm:grid-cols-3 gap-4 items-end">
                            <label className="text-xs text-mute">Capital (₹)
                                <input type="number" value={capital} onChange={(e) => setCapital(+e.target.value)} className="mt-1 w-full bg-raised border border-line rounded-md px-2 py-1.5 num text-ink" />
                            </label>
                            <label className="text-xs text-mute">Risk per trade (%)
                                <input type="number" step="0.25" value={riskPct} onChange={(e) => setRiskPct(+e.target.value)} className="mt-1 w-full bg-raised border border-line rounded-md px-2 py-1.5 num text-ink" />
                            </label>
                            <Metric label="Max units" value={qty.toLocaleString('en-IN')} sub={`₹${fmt.pts(capital * riskPct / 100)} risk over ${fmt.pts(stopDist)} pts`} />
                        </div>
                    </Disclosure>
                )}
            </div>
        </Card>
    );
}

function Scenario({ head, body, tone }: { head: string; body: string; tone: string }) {
    return (
        <div className="bg-raised rounded-lg p-3">
            <div className={`text-xs font-semibold mb-1 num ${tone}`}>{head}</div>
            <p className="text-mute text-xs leading-relaxed">{body}</p>
        </div>
    );
}

/* ----------------------------------------------------------------- 09:15 */

function PostOpenPanel({ f }: { f: Forecast }) {
    const [open, setOpen] = useState('');
    const [res, setRes] = useState<PostOpen | null>(null);
    const [err, setErr] = useState('');
    async function go(e: React.FormEvent) {
        e.preventDefault();
        setErr('');
        try {
            const r = await fetch(`/api/post-open?open_price=${open}`);
            if (!r.ok) throw new Error('Enter a valid NIFTY opening price');
            setRes(await r.json());
        } catch (e: any) { setErr(e.message); setRes(null); }
    }
    return (
        <Card title="At 09:15, enter the real open" term="postOpen">
            <form onSubmit={go} className="flex gap-2">
                <label className="sr-only" htmlFor="open-price">Opening price</label>
                <input id="open-price" value={open} onChange={(e) => setOpen(e.target.value)} placeholder={`e.g. ${Math.round(f.predicted_open)}`}
                    inputMode="decimal" className="flex-1 min-w-0 bg-raised border border-line rounded-md px-3 py-2 num" />
                <button type="submit" className="px-4 py-2 rounded-md bg-accent text-white text-sm font-medium hover:opacity-90">Update</button>
            </form>
            {err && <p className="text-xs text-down mt-2">{err}</p>}
            {res ? (
                <div className="mt-4 grid grid-cols-2 gap-4">
                    <Metric label="Actual gap" value={<span className="text-xl">{fmt.pct(res.actual_gap_pct)}</span>} tone={tone(res.actual_gap_pct)} sub={`${fmt.pct(res.gap_surprise_pct)} vs forecast`} />
                    <Metric label="Intraday call" value={<span className="text-xl">{res.call}</span>} tone={res.call === 'LONG' ? 'text-up' : res.call === 'SHORT' ? 'text-down' : 'text-warn'} sub={`${(res.confidence * 100).toFixed(0)}% confidence`} />
                    <div className="col-span-2 text-xs text-mute">Range from open <span className="num text-ink">{fmt.pts(res.exp_low)}–{fmt.pts(res.exp_high)}</span>. {res.note}</div>
                </div>
            ) : (
                <p className="text-xs text-mute mt-3">Once the market opens, type the first price to see how the call changes.</p>
            )}
        </Card>
    );
}

/* ----------------------------------------------------------------- bottom row */

function WhyCard({ f }: { f: Forecast }) {
    const top = f.drivers.slice(0, 4);
    const max = Math.max(...f.drivers.map((d) => Math.abs(d.contribution_bps)), 1);
    return (
        <Card title="Why this forecast" term="drivers" right={<MoreLink href="/why">Full breakdown</MoreLink>}>
            <ul className="space-y-2.5">
                {top.map((d) => (
                    <li key={d.feature} className="text-sm">
                        <div className="flex justify-between gap-2">
                            <span className="truncate">{d.label}</span>
                            <span className={`num text-xs ${d.contribution_bps >= 0 ? 'text-up' : 'text-down'}`}>{d.contribution_bps >= 0 ? '+' : ''}{d.contribution_bps.toFixed(1)} bps</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-raised mt-1 overflow-hidden">
                            <div className={`h-full rounded-full ${d.contribution_bps >= 0 ? 'bg-up' : 'bg-down'}`} style={{ width: `${(Math.abs(d.contribution_bps) / max) * 100}%` }} />
                        </div>
                    </li>
                ))}
            </ul>
            <p className="text-xs text-mute mt-3">Green pushes the open up, red pushes it down. <HoverCard k="bps">What is a bp?</HoverCard></p>
        </Card>
    );
}

function MarketsCard({ f }: { f: Forecast }) {
    const rows = f.global_snapshot.filter((g) => g.value != null);
    const isYield = (k: string) => k === 'g_us10y';
    const mag = (g: { key: string; value: number | null }) => Math.abs((g.value ?? 0) * (isYield(g.key) ? 0.1 : 1));
    const sorted = [...rows].sort((a, b) => mag(b) - mag(a));
    const Row = ({ g }: { g: (typeof rows)[number] }) => (
        <li className="flex justify-between py-1.5 text-sm">
            <span className="text-mute truncate">{g.label}</span>
            <span className={`num ${isYield(g.key) ? '' : tone(g.value!)}`}>{isYield(g.key) ? `${fmt.signed(g.value! * 100, 1)} bps` : fmt.pct(g.value!)}</span>
        </li>
    );
    return (
        <Card title="Overnight markets" term="overnight" right={<MoreLink href="/why#markets">Details</MoreLink>}>
            <ul className="divide-y divide-line/70">{sorted.slice(0, 4).map((g) => <Row key={g.key} g={g} />)}</ul>
            {sorted.length > 4 && (
                <Disclosure title={<span className="text-xs text-mute">Show all {sorted.length}</span>}>
                    <ul className="divide-y divide-line/70">{sorted.slice(4).map((g) => <Row key={g.key} g={g} />)}</ul>
                </Disclosure>
            )}
        </Card>
    );
}

function NewsCard() {
    const { data, loading } = useApi<News>('/api/news', 15 * 60_000);
    return (
        <Card title="News mood" term="news" className="md:col-span-2 xl:col-span-1"
            right={data && <Badge kind={data.label === 'Bullish' ? 'up' : data.label === 'Bearish' ? 'down' : 'neutral'}>{data.label}</Badge>}>
            {loading && <Skeleton className="h-32" />}
            {data && (
                <>
                    <div className="text-xs text-mute mb-3 flex items-center gap-2"><Newspaper size={13} />
                        {data.n} headlines · <span className="text-up">{data.n_pos} positive</span> · <span className="text-down">{data.n_neg} negative</span>
                    </div>
                    <ul className="space-y-2.5">
                        {data.headlines.slice(0, 3).map((h) => (
                            <li key={h.title} className="text-sm flex gap-2">
                                <span className={`mt-1.5 w-1.5 h-1.5 rounded-full shrink-0 ${h.score > 0 ? 'bg-up' : h.score < 0 ? 'bg-down' : 'bg-mute'}`} />
                                <a href={h.link} target="_blank" rel="noreferrer" className="hover:text-accent line-clamp-2">{h.title}</a>
                            </li>
                        ))}
                    </ul>
                    <div className="mt-3"><MoreLink href="/why#news">All headlines</MoreLink></div>
                </>
            )}
        </Card>
    );
}
