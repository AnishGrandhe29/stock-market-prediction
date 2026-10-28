'use client';
import { useState } from 'react';
import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AlertTriangle, Newspaper, RefreshCw, ShieldCheck } from 'lucide-react';
import { fmt, Forecast, News, PostOpen, tone, useApi } from '@/lib/api';
import { Badge, Card, ErrorBox, InfoTip, ProbBar, RangeStrip, Skeleton, Stat } from '@/components/ui';

const regimeKind = (l: string) => (l === 'Uptrend' ? 'up' : l === 'Downtrend' || l.startsWith('High') ? 'down' : 'warn');

export default function Briefing() {
    const { data: f, error, loading, reload } = useApi<Forecast>('/api/forecast', 5 * 60_000);
    if (error && !f) return <ErrorBox message={error} retry={reload} />;
    if (loading || !f) return (
        <div className="grid gap-4 md:grid-cols-3">
            {[0, 1, 2].map((i) => <Skeleton key={i} className="h-44" />)}
            <Skeleton className="h-64 md:col-span-2" /><Skeleton className="h-64" />
        </div>
    );
    const d = f.direction;
    const bullish = d.p_up >= 0.5;

    return (
        <div className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                    <div className="label">Pre-market briefing</div>
                    <h1 className="text-2xl font-semibold">{fmt.date(f.target_date)}</h1>
                    <p className="text-xs text-mute mt-1">Built from data through the {fmt.date(f.as_of)} close and the latest global closes. Model trained through {f.model.trained_through}. Generated {new Date(f.generated_at).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' })} IST; refreshes every 5 minutes.</p>
                </div>
                <div className="flex items-center gap-2">
                    <Badge kind={regimeKind(f.regime.label) as any}>{f.regime.label}</Badge>
                    {f.vix.level && <Badge kind="neutral">India VIX {f.vix.level.toFixed(1)}</Badge>}
                    <button onClick={reload} aria-label="Refresh" className="p-2 rounded-md text-mute hover:text-ink hover:bg-raised"><RefreshCw size={15} /></button>
                </div>
            </div>

            <Verdict f={f} />

            <div className="grid gap-4 lg:grid-cols-3">
                <Card title={<>Predicted open<InfoTip text="Previous close x (1 + expected gap). The model's strongest output: the overnight US move explains most of it." /></>}>
                    <div className="flex items-baseline gap-3">
                        <span className="num text-4xl font-semibold">{fmt.pts(f.predicted_open, 0)}</span>
                        <span className={`num text-lg ${tone(f.gap.pts)}`}>{fmt.signed(f.gap.pts, 0)} ({fmt.pct(f.gap.pct)})</span>
                    </div>
                    <div className="mt-3 flex flex-wrap gap-2 items-center">
                        <Badge kind={f.gap.pct > 0.0012 ? 'up' : f.gap.pct < -0.0012 ? 'down' : 'neutral'}>{f.gap.bucket}</Badge>
                        <span className="text-xs text-mute">P(opens above previous close) <b className="num text-ink">{(f.gap.p_gap_up * 100).toFixed(0)}%</b></span>
                    </div>
                    <div className="mt-4 text-xs text-mute">80% interval</div>
                    <div className="num text-sm">{fmt.pts(f.gap.lo_open)} <span className="text-mute">to</span> {fmt.pts(f.gap.hi_open)}</div>
                    <RangeStrip prev={f.prev_close} open={f.predicted_open} openLo={f.gap.lo_open} openHi={f.gap.hi_open} dayLo={f.range.exp_low} dayHi={f.range.exp_high} />
                </Card>

                <Card title={<>Day direction<InfoTip text="Probability that the close ends above the previous close. It includes the gap, so it is partly driven by it. Confidence below 56% had no proven edge." /></>}>
                    <div className="flex items-center justify-between mb-3">
                        <span className={`text-2xl font-semibold ${bullish ? 'text-up' : 'text-down'}`}>{d.label}</span>
                        <Badge kind={d.confidence >= d.edge_threshold ? 'accent' : 'neutral'}>
                            {(d.confidence * 100).toFixed(0)}% confidence
                        </Badge>
                    </div>
                    <ProbBar pUp={d.p_up} />
                    <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
                        <div><div className="label">Expected move</div><div className={`num text-sm ${tone(d.expected_cc_pct)}`}>{fmt.pct(d.expected_cc_pct)}</div></div>
                        <div><div className="label">80% range</div><div className="num text-sm">{fmt.pct(d.cc_lo_pct)} to {fmt.pct(d.cc_hi_pct)}</div></div>
                    </div>
                    <p className="text-xs text-mute mt-3">
                        {d.hist_accuracy_at_confidence != null
                            ? <>Out-of-sample, days with this confidence level were called correctly <b className="text-ink">{(d.hist_accuracy_at_confidence * 100).toFixed(0)}%</b> of the time.</>
                            : 'Historical accuracy unavailable.'}
                    </p>
                </Card>

                <Card title={<>Expected day range<InfoTip text="Expected high minus low for the day, from a volatility model. Use it to size stops and judge whether a move is unusual." /></>}>
                    <div className="num text-4xl font-semibold">{fmt.pts(f.range.pts)} <span className="text-base text-mute font-normal">pts</span></div>
                    <div className="text-xs text-mute mt-1">{fmt.pct(f.range.pct, 2, false)} of price (high minus low)</div>
                    <div className="mt-4 grid grid-cols-2 gap-3">
                        <Stat label="Likely high" value={fmt.pts(f.range.exp_high)} tone="text-up" />
                        <Stat label="Likely low" value={fmt.pts(f.range.exp_low)} tone="text-down" />
                    </div>
                    <p className="text-xs text-mute mt-3">{f.regime.note}</p>
                </Card>
            </div>

            <div className="grid gap-4 lg:grid-cols-3 items-start">
                <TradePlan f={f} />
                <Ladder f={f} />
            </div>

            <div className="grid gap-4 lg:grid-cols-3">
                <Card title={<>Why this gap? Top drivers (basis points)<InfoTip text="Exact additive contributions of each input to the expected gap in the linear model. Green pushes the open higher, red lower." /></>} className="lg:col-span-2">
                    <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={f.drivers} layout="vertical" margin={{ left: 10, right: 20 }}>
                                <XAxis type="number" tick={{ fill: 'rgb(var(--mute))', fontSize: 11 }} stroke="rgb(var(--line))" />
                                <YAxis type="category" dataKey="label" width={170} tick={{ fill: 'rgb(var(--ink))', fontSize: 12 }} stroke="rgb(var(--line))" />
                                <Tooltip cursor={{ fill: 'rgb(var(--raised))' }} contentStyle={{ background: 'rgb(var(--panel))', border: '1px solid rgb(var(--line))', borderRadius: 8 }}
                                    formatter={(v: number) => [`${v.toFixed(1)} bps`, 'Contribution']} />
                                <ReferenceLine x={0} stroke="rgb(var(--mute))" />
                                <Bar dataKey="contribution_bps" radius={3} isAnimationActive={false}>
                                    {f.drivers.map((x) => <Cell key={x.feature} fill={x.contribution_bps >= 0 ? 'rgb(var(--up))' : 'rgb(var(--down))'} />)}
                                </Bar>
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                    <p className="text-xs text-mute">Exact additive contributions from the linear gap model (coefficient × standardised input). Green pushes the open higher, red lower.</p>
                </Card>
                <Card title="Overnight global cues">
                    <ul className="divide-y divide-line">
                        {f.global_snapshot.map((g) => (
                            <li key={g.key} className="flex justify-between py-1.5 text-sm">
                                <span className="text-mute">{g.label}</span>
                                <span className={`num ${g.value == null ? 'text-mute' : g.key === 'g_us10y' ? '' : tone(g.value)}`}>
                                    {g.value == null ? 'n/a' : g.key === 'g_us10y' ? `${fmt.signed(g.value * 100, 1)} bps` : fmt.pct(g.value)}
                                </span>
                            </li>
                        ))}
                    </ul>
                </Card>
            </div>

            <div className="grid gap-4 lg:grid-cols-2 items-start">
                <PostOpenPanel f={f} />
                <NewsPanel />
            </div>
        </div>
    );
}

function TradePlan({ f }: { f: Forecast }) {
    const p = f.plan;
    const [capital, setCapital] = useState(500000);
    const [riskPct, setRiskPct] = useState(1);
    const none = p.side == null;
    const stopDist = p.stop && p.entry_zone ? Math.abs((p.entry_zone[0] + p.entry_zone[1]) / 2 - p.stop) : 0;
    const qty = stopDist > 0 ? Math.floor((capital * riskPct / 100) / stopDist) : 0;
    return (
        <Card title="Trade plan" className="lg:col-span-2"
            right={<Badge kind={none ? 'neutral' : p.side === 'LONG' ? 'up' : 'down'}>{p.action}</Badge>}>
            <div className="flex gap-3 items-start">
                {none ? <AlertTriangle className="text-warn shrink-0 mt-0.5" size={18} /> : <ShieldCheck className="text-accent shrink-0 mt-0.5" size={18} />}
                <p className="text-sm">{p.reason}</p>
            </div>
            {!none && p.entry_zone && (
                <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mt-5">
                    <Stat label="Entry zone" value={`${fmt.pts(p.entry_zone[0])}–${fmt.pts(p.entry_zone[1])}`} />
                    <Stat label="Stop" value={fmt.pts(p.stop!)} tone="text-down" />
                    <Stat label="Target 1" value={fmt.pts(p.target_1!)} tone="text-up" />
                    <Stat label="Target 2" value={fmt.pts(p.target_2!)} tone="text-up" />
                    <Stat label="R:R (T1)" value={p.risk_reward_t1!.toFixed(2)} />
                </div>
            )}
            {!none && (
                <div className="mt-5 pt-4 border-t border-line grid sm:grid-cols-3 gap-4 items-end">
                    <label className="text-xs text-mute">Capital (₹)
                        <input type="number" value={capital} onChange={(e) => setCapital(+e.target.value)} className="mt-1 w-full bg-raised border border-line rounded-md px-2 py-1.5 num text-ink" />
                    </label>
                    <label className="text-xs text-mute">Risk per trade (%)
                        <input type="number" step="0.25" value={riskPct} onChange={(e) => setRiskPct(+e.target.value)} className="mt-1 w-full bg-raised border border-line rounded-md px-2 py-1.5 num text-ink" />
                    </label>
                    <Stat label="Max units (index pts × units)" value={qty.toLocaleString('en-IN')} sub={`Risk ₹${fmt.pts(capital * riskPct / 100)} over ${fmt.pts(stopDist)} pts`} />
                </div>
            )}
            {none && (
                <div className="mt-5 grid sm:grid-cols-3 gap-3 text-sm">
                    <div className="bg-raised rounded-lg p-3"><div className="label mb-1 text-up">Opens above {fmt.pts(f.range.exp_high)}</div><p className="text-mute text-xs">Gap larger than expected. Watch R1 {fmt.pts(f.levels.R1)}; acceptance above it favours continuation, rejection favours a fade.</p></div>
                    <div className="bg-raised rounded-lg p-3"><div className="label mb-1">Opens {fmt.pts(f.range.exp_low)}–{fmt.pts(f.range.exp_high)}</div><p className="text-mute text-xs">In line with the forecast. Expect range trade around pivot {fmt.pts(f.levels.P)}; no edge to force a position.</p></div>
                    <div className="bg-raised rounded-lg p-3"><div className="label mb-1 text-down">Opens below {fmt.pts(f.range.exp_low)}</div><p className="text-mute text-xs">Weaker than expected. S1 {fmt.pts(f.levels.S1)} is first support; a break below with volume exposes S2 {fmt.pts(f.levels.S2)}.</p></div>
                </div>
            )}
            <p className="text-xs text-mute mt-4">Levels are scaled from the model’s expected range. Intraday direction after the open has shown little reliable edge in testing, so the plan is gated on close-to-close confidence.</p>
        </Card>
    );
}

function Ladder({ f }: { f: Forecast }) {
    const rows: { label: string; v: number; kind: string }[] = [
        { label: 'R3', v: f.levels.R3, kind: 'res' }, { label: 'R2', v: f.levels.R2, kind: 'res' }, { label: 'R1', v: f.levels.R1, kind: 'res' },
        { label: 'Likely high', v: f.range.exp_high, kind: 'rng' }, { label: 'Predicted open', v: f.predicted_open, kind: 'open' },
        { label: 'Pivot', v: f.levels.P, kind: 'piv' }, { label: 'Prev close', v: f.prev_close, kind: 'prev' },
        { label: 'Likely low', v: f.range.exp_low, kind: 'rng' },
        { label: 'S1', v: f.levels.S1, kind: 'sup' }, { label: 'S2', v: f.levels.S2, kind: 'sup' }, { label: 'S3', v: f.levels.S3, kind: 'sup' },
    ].sort((a, b) => b.v - a.v);
    const color = (k: string) => (k === 'res' ? 'text-down' : k === 'sup' ? 'text-up' : k === 'open' ? 'text-accent' : k === 'rng' ? 'text-warn' : 'text-ink');
    return (
        <Card title={<>Key levels<InfoTip text="Pivot points from the previous session. The grey number is the distance in points from the predicted open." /></>}>
            <ul className="divide-y divide-line">
                {rows.map((r) => (
                    <li key={r.label} className={`flex justify-between py-1.5 text-sm ${r.kind === 'open' ? 'bg-accent/10 -mx-2 px-2 rounded' : ''}`}>
                        <span className={color(r.kind)}>{r.label}</span>
                        <span className="flex items-baseline gap-3">
                            <span className="num text-xs text-mute w-14 text-right">{r.kind === 'open' ? '' : fmt.signed(r.v - f.predicted_open)}</span>
                            <span className="num w-16 text-right">{fmt.pts(r.v)}</span>
                        </span>
                    </li>
                ))}
            </ul>
        </Card>
    );
}

function PostOpenPanel({ f }: { f: Forecast }) {
    const [open, setOpen] = useState('');
    const [res, setRes] = useState<PostOpen | null>(null);
    const [err, setErr] = useState('');
    async function go() {
        setErr('');
        try {
            const r = await fetch(`/api/post-open?open_price=${open}`);
            if (!r.ok) throw new Error('Enter a valid NIFTY opening price');
            setRes(await r.json());
        } catch (e: any) { setErr(e.message); setRes(null); }
    }
    return (
        <Card title="At 09:15 — update with the real open">
            <div className="flex gap-2">
                <input value={open} onChange={(e) => setOpen(e.target.value)} placeholder={`e.g. ${Math.round(f.predicted_open)}`}
                    inputMode="decimal" className="flex-1 bg-raised border border-line rounded-md px-3 py-2 num" />
                <button onClick={go} className="px-4 py-2 rounded-md bg-accent text-white text-sm font-medium hover:opacity-90">Update</button>
            </div>
            {err && <p className="text-xs text-down mt-2">{err}</p>}
            {res && (
                <div className="mt-4 grid grid-cols-2 gap-4">
                    <Stat label="Actual gap" value={fmt.pct(res.actual_gap_pct)} tone={tone(res.actual_gap_pct)} sub={`Surprise vs forecast ${fmt.pct(res.gap_surprise_pct)}`} />
                    <Stat label="Intraday call" value={res.call} tone={res.call === 'LONG' ? 'text-up' : res.call === 'SHORT' ? 'text-down' : 'text-mute'} sub={`${(res.confidence * 100).toFixed(0)}% confidence`} />
                    <Stat label="Range from open" value={`${fmt.pts(res.exp_low)}–${fmt.pts(res.exp_high)}`} />
                    <p className="text-xs text-mute self-end">{res.note}</p>
                </div>
            )}
        </Card>
    );
}

function NewsPanel() {
    const { data, loading } = useApi<News>('/api/news', 15 * 60_000);
    return (
        <Card title="News sentiment (context only)" right={data && <Badge kind={data.label === 'Bullish' ? 'up' : data.label === 'Bearish' ? 'down' : 'neutral'}>{data.label}</Badge>}>
            {loading && <Skeleton className="h-40" />}
            {data && (
                <>
                    <div className="text-xs text-mute mb-2 flex items-center gap-2"><Newspaper size={13} />
                        {data.n} headlines · {data.n_pos} positive · {data.n_neg} negative · lexicon scored, not a model input
                    </div>
                    <ul className="space-y-2 max-h-64 overflow-auto pr-1">
                        {data.headlines.slice(0, 10).map((h) => (
                            <li key={h.title} className="text-sm flex gap-2">
                                <span className={`mt-1.5 w-1.5 h-1.5 rounded-full shrink-0 ${h.score > 0 ? 'bg-up' : h.score < 0 ? 'bg-down' : 'bg-mute'}`} />
                                <a href={h.link} target="_blank" rel="noreferrer" className="hover:text-accent">{h.title}<span className="text-mute text-xs"> · {h.source}</span></a>
                            </li>
                        ))}
                    </ul>
                </>
            )}
        </Card>
    );
}

function Verdict({ f }: { f: Forecast }) {
    const p = f.plan, d = f.direction;
    const trade = p.side != null;
    const gapUp = f.gap.pct > 0.0012, gapDown = f.gap.pct < -0.0012;
    const summary = trade
        ? `${p.side === 'LONG' ? 'Long' : 'Short'} bias at ${(p.confidence * 100).toFixed(0)}% confidence. Expect an open near ${fmt.pts(f.predicted_open)}; respect the stop at ${fmt.pts(p.stop!)}.`
        : `Expect ${gapUp ? 'a gap-up' : gapDown ? 'a gap-down' : 'a flat open'} near ${fmt.pts(f.predicted_open)}, but day direction (${(d.confidence * 100).toFixed(0)}%) is below the ${(d.edge_threshold * 100).toFixed(0)}% level where the model showed an edge. Wait for the open.`;
    const cell = 'rounded-lg bg-raised px-4 py-3';
    return (
        <section aria-label="Summary" className="card p-4 sm:p-5">
            <div className="grid gap-3 sm:grid-cols-3">
                <div className={cell}>
                    <div className="label">Opening bias</div>
                    <div className={`text-xl font-semibold ${gapUp ? 'text-up' : gapDown ? 'text-down' : 'text-mute'}`}>{f.gap.bucket}</div>
                    <div className="num text-xs text-mute">{fmt.signed(f.gap.pts, 0)} pts · {(f.gap.p_gap_up * 100).toFixed(0)}% chance above prev close</div>
                </div>
                <div className={cell}>
                    <div className="label">Day bias</div>
                    <div className={`text-xl font-semibold ${d.p_up >= 0.5 ? 'text-up' : 'text-down'}`}>{d.label} <span className="num text-sm text-mute font-normal">{(d.confidence * 100).toFixed(0)}%</span></div>
                    <div className="text-xs text-mute">{d.confidence >= d.edge_threshold ? 'Clears the validated edge level' : 'Below the validated edge level'}</div>
                </div>
                <div className={cell}>
                    <div className="label">Action</div>
                    <div className={`text-xl font-semibold ${!trade ? 'text-warn' : p.side === 'LONG' ? 'text-up' : 'text-down'}`}>{p.action}</div>
                    <div className="text-xs text-mute">{trade ? 'Risk-managed plan below' : 'No tradable edge right now'}</div>
                </div>
            </div>
            <p className="text-sm mt-3">{summary}</p>
        </section>
    );
}
