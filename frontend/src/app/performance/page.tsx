'use client';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Bar, BarChart, ReferenceLine } from 'recharts';
import { AlertCircle, CheckCircle2, XCircle } from 'lucide-react';
import { useMode } from '@/lib/mode';
import { SimplePerformance } from '@/components/simple';
import { Evaluation, TrackRow, useApi } from '@/lib/api';
import { Card, Disclosure, ErrorBox, HoverCard, Metric, MoreLink, PageHeader, Skeleton } from '@/components/ui';

const axis = { tick: { fill: 'rgb(var(--mute))', fontSize: 11 }, stroke: 'rgb(var(--line))' };
const tip = { contentStyle: { background: 'rgb(var(--panel))', border: '1px solid rgb(var(--line))', borderRadius: 8 } };
const pc = (n: number | null | undefined, d = 1) => (n == null ? '—' : `${(n * 100).toFixed(d)}%`);

export default function Performance() {
    const { mode } = useMode();
    return mode === 'simple' ? <SimplePerformance /> : <DetailedPerformance />;
}

function DetailedPerformance() {
    const { data, error, reload } = useApi<Evaluation>('/api/evaluation');
    const { data: track } = useApi<TrackRow[]>('/api/track-record');
    if (error) return <ErrorBox message={error} retry={reload} />;
    if (!data) return <div className="grid gap-5 md:grid-cols-3"><Skeleton className="h-48" /><Skeleton className="h-48" /><Skeleton className="h-48" /></div>;
    const m = data.report.metrics;
    const bt = data.report.backtest;
    const prod = m.gap.find((g) => g.model.startsWith('Ensemble'))!;
    const base = m.gap.find((g) => g.model.startsWith('US-futures'))!;
    const alwaysUp = m.gap.find((g) => g.model.startsWith('Always'))!;
    const zero = m.gap[0];

    return (
        <div>
            <PageHeader eyebrow="Model performance" title="Can you trust the forecast?"
                sub={<>Scored on {m.n_test_days.toLocaleString()} trading days the model never saw ({m.test_start.slice(0, 4)}–{m.test_end.slice(0, 4)}), using a <HoverCard k="walkForward">walk-forward test</HoverCard>. Here is the short answer for each output.</>} />

            <div className="grid gap-5 md:grid-cols-3">
                <Score status="good" title="Opening gap" verdict="Reliable"
                    stat={pc(prod.directional_acc)} statLabel="direction right"
                    vs={<>vs {pc(alwaysUp.directional_acc)} for <HoverCard k="baseline">always guessing up</HoverCard></>}
                    advice={`Strongest on big gaps: ${pc(m.gap_big_moves.model_dir_acc, 0)} right when the gap is over ${m.gap_big_moves.threshold_bps} bps.`} />
                <Score status="mixed" title="Day direction" verdict="Use only when confident"
                    stat={pc(m.cc_direction['acc_when_conf_0.6'])} statLabel="right at 60%+ confidence"
                    vs={<>reached on {pc(m.cc_direction['share_of_days_conf_0.6'], 0)} of days · overall {pc(m.cc_direction.accuracy)}</>}
                    advice="Below the 56% edge bar the plan says NO TRADE for this reason." />
                <Score status="bad" title="Direction after the open" verdict="Not reliable"
                    stat={pc(m.intraday_direction_postopen.accuracy)} statLabel="right"
                    vs={<>a coin flip (base rate {pc(m.intraday_direction_postopen.base_rate_up)})</>}
                    advice="Treat the 09:15 update as a tiebreaker, never as a signal on its own." />
            </div>

            <Card className="mt-5">
                <div className="grid gap-6 grid-cols-2 lg:grid-cols-4">
                    <Metric label="Gap error" term="mae" value={`${prod.mae_bps!.toFixed(1)} bps`} sub={`Guessing zero gap: ${zero.mae_bps!.toFixed(1)} bps`} />
                    <Metric label="Likely range hit" term="coverage" value={pc(m.gap_interval_coverage_80)} sub="Target 80%: a bit too narrow" />
                    <Metric label="Range error" term="expectedRange" value={`${m.range.mae_bps_model.toFixed(1)} bps`} sub={`Simple ATR rule: ${m.range.mae_bps_atr_baseline.toFixed(1)} bps`} />
                    <Metric label="Days tested" term="walkForward" value={m.n_test_days.toLocaleString()} sub="Refit every quarter" />
                </div>
            </Card>

            <div className="grid gap-5 lg:grid-cols-12 mt-5">
                <Card title="See the evidence" className="lg:col-span-8">
                    <Disclosure title="Gap model vs simple rules" term="baseline" summary={`${pc(prod.directional_acc)} vs ${pc(base.directional_acc)} for the US-futures rule`}>
                        <div className="overflow-x-auto">
                            <table className="w-full text-sm">
                                <thead><tr className="text-left text-xs text-mute"><th className="py-2 font-medium">Model</th><th className="font-medium">Avg miss (bps)</th><th className="font-medium">Direction</th><th className="font-medium">Correlation</th></tr></thead>
                                <tbody className="num">
                                    {m.gap.map((g) => (
                                        <tr key={g.model} className={`border-t border-line/70 ${g.model.startsWith('Ensemble') ? 'text-accent font-semibold' : ''}`}>
                                            <td className="py-2 font-sans">{g.model.replace(' (production)', ' (used in app)')}</td>
                                            <td>{g.mae_bps == null ? '—' : g.mae_bps.toFixed(1)}</td>
                                            <td>{pc(g.directional_acc)}</td><td>{g.corr == null ? '—' : g.corr.toFixed(2)}</td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                        <p className="text-xs text-mute mt-3">Most of the predictability comes from the overnight US move; the model adds a small but real edge over a one-line rule built on it.</p>
                    </Disclosure>

                    <Disclosure title="Are the probabilities honest?" term="calibration" summary="Predicted and realised match in every band">
                        <div className="h-64">
                            <ResponsiveContainer>
                                <BarChart data={m.calibration_cc.map((c) => ({ bin: c.bin.replace('(0.0,', '(0,'), Predicted: c.predicted * 100, Realised: c.realised * 100 }))}>
                                    <CartesianGrid stroke="rgb(var(--line))" vertical={false} />
                                    <XAxis dataKey="bin" {...axis} /><YAxis domain={[0, 80]} {...axis} unit="%" />
                                    <Tooltip {...tip} formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend wrapperStyle={{ fontSize: 12 }} />
                                    <Bar isAnimationActive={false} dataKey="Predicted" fill="rgb(var(--mute))" radius={3} />
                                    <Bar isAnimationActive={false} dataKey="Realised" fill="rgb(var(--accent))" radius={3} />
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                        <p className="text-xs text-mute mt-2">When the model said about 66% up, the market closed up about 66% of the time. You can read its probabilities at face value.</p>
                    </Disclosure>

                    <Disclosure title="Is it stable over time?" summary="Softer since 2024">
                        <div className="h-64">
                            <ResponsiveContainer>
                                <LineChart data={m.by_year.map((y) => ({ year: y.year, 'Gap direction': y.gap_dir_acc * 100, 'Day direction': y.cc_dir_acc * 100 }))}>
                                    <CartesianGrid stroke="rgb(var(--line))" vertical={false} />
                                    <XAxis dataKey="year" {...axis} /><YAxis domain={[40, 90]} {...axis} unit="%" />
                                    <ReferenceLine y={66} stroke="rgb(var(--warn))" strokeDasharray="4 4" label={{ value: 'always up', fill: 'rgb(var(--warn))', fontSize: 10, position: 'insideTopLeft' }} />
                                    <Tooltip {...tip} formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend wrapperStyle={{ fontSize: 12 }} />
                                    <Line isAnimationActive={false} dataKey="Gap direction" stroke="rgb(var(--up))" dot={false} strokeWidth={2} />
                                    <Line isAnimationActive={false} dataKey="Day direction" stroke="rgb(var(--accent))" dot={false} strokeWidth={2} />
                                </LineChart>
                            </ResponsiveContainer>
                        </div>
                        <p className="text-xs text-mute mt-2">Accuracy slipped from 2024, consistent with global cues being priced in earlier (for example via GIFT Nifty). Watch the live track record.</p>
                    </Disclosure>

                    <Disclosure title="Could you trade it?" term="sharpe" summary={`Best Sharpe ${bt.pre_open_model.sharpe.toFixed(2)} after ${data.report.cost_bps} bps costs`}>
                        <div className="h-64">
                            <ResponsiveContainer>
                                <LineChart data={data.equity}>
                                    <CartesianGrid stroke="rgb(var(--line))" vertical={false} />
                                    <XAxis dataKey="date" {...axis} ticks={data.equity.filter((r, i, a) => i === 0 || r.date.slice(0, 4) !== a[i - 1].date.slice(0, 4)).map((r) => r.date)} tickFormatter={(d) => d.slice(0, 4)} />
                                    <YAxis scale="log" domain={['auto', 'auto']} {...axis} tickFormatter={(v) => v.toFixed(1) + 'x'} />
                                    <Tooltip {...tip} formatter={(v: number) => v.toFixed(2) + 'x'} /><Legend wrapperStyle={{ fontSize: 12 }} />
                                    <Line isAnimationActive={false} dataKey="model_pre_open" name="Model, pre-open signal" stroke="rgb(var(--accent))" dot={false} strokeWidth={2} />
                                    <Line isAnimationActive={false} dataKey="model_post_open" name="Model, post-open signal" stroke="rgb(var(--up))" dot={false} strokeWidth={2} />
                                    <Line isAnimationActive={false} dataKey="always_long" name="Always long, open→close" stroke="rgb(var(--down))" dot={false} strokeWidth={1.5} />
                                </LineChart>
                            </ResponsiveContainer>
                        </div>
                        <div className="grid sm:grid-cols-3 gap-3 mt-3">
                            {Object.entries(bt).map(([k, s]) => (
                                <div key={k} className="bg-raised rounded-lg p-3 text-sm">
                                    <div className="text-xs text-mute mb-1 capitalize">{k.replace(/_/g, ' ')}</div>
                                    <div className="num">Return {pc(s.total_return, 0)} · Sharpe {s.sharpe.toFixed(2)}</div>
                                    <div className="num text-mute text-xs">Max drawdown {pc(s.max_drawdown, 0)} · {s.trades} trades</div>
                                </div>
                            ))}
                        </div>
                        <p className="text-xs text-mute mt-3">Enter at the open, exit at the close, only when confident. The edge is thin and would not survive realistic slippage: the model’s value is the pre-open picture, not intraday scalping. <HoverCard k="drawdown">Drawdown?</HoverCard></p>
                    </Disclosure>
                </Card>

                <TrackSummary track={track} />
            </div>
        </div>
    );
}

function Score({ status, title, verdict, stat, statLabel, vs, advice }: { status: 'good' | 'mixed' | 'bad'; title: string; verdict: string; stat: string; statLabel: string; vs: React.ReactNode; advice: string }) {
    const s = {
        good: { Icon: CheckCircle2, c: 'text-up', bg: 'bg-up/10' },
        mixed: { Icon: AlertCircle, c: 'text-warn', bg: 'bg-warn/10' },
        bad: { Icon: XCircle, c: 'text-down', bg: 'bg-down/10' },
    }[status];
    return (
        <section className="card p-5">
            <div className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ${s.bg} ${s.c}`}><s.Icon size={14} /> {verdict}</div>
            <h2 className="text-sm font-semibold mt-3">{title}</h2>
            <div className="flex items-baseline gap-2 mt-1">
                <span className={`num text-4xl font-semibold ${s.c}`}>{stat}</span>
                <span className="text-sm text-mute">{statLabel}</span>
            </div>
            <div className="text-xs text-mute mt-1">{vs}</div>
            <p className="text-sm mt-3 pt-3 border-t border-line/70">{advice}</p>
        </section>
    );
}

function TrackSummary({ track }: { track: TrackRow[] | null }) {
    const scored = (track ?? []).filter((t) => t.gap_correct != null);
    const gapHits = scored.filter((t) => t.gap_correct).length;
    const dirHits = scored.filter((t) => t.direction_correct).length;
    return (
        <Card title="Live track record" term="trackRecord" className="lg:col-span-4" right={<MoreLink href="/track-record">Full record</MoreLink>}>
            {!track ? <Skeleton className="h-40" /> : (
                <>
                    <div className="grid grid-cols-3 gap-3">
                        <Metric label="Scored" value={scored.length} />
                        <Metric label="Gap right" value={scored.length ? pc(gapHits / scored.length, 0) : '—'} />
                        <Metric label="Day right" value={scored.length ? pc(dirHits / scored.length, 0) : '—'} />
                    </div>
                    <ul className="mt-4 divide-y divide-line/70 text-sm">
                        {track.slice(0, 5).map((t) => (
                            <li key={t.date} className="flex justify-between py-2">
                                <span className="num">{t.date}</span>
                                <span className="text-xs">{t.gap_correct == null ? <span className="text-mute">pending</span> : <><span className={t.gap_correct ? 'text-up' : 'text-down'}>gap {t.gap_correct ? '✓' : '✗'}</span> · <span className={t.direction_correct ? 'text-up' : 'text-down'}>day {t.direction_correct ? '✓' : '✗'}</span></>}</span>
                            </li>
                        ))}
                    </ul>
                    {!scored.length && <p className="text-xs text-mute mt-3">Forecasts are saved before each session and scored after the close. The first results appear after the next trading day.</p>}
                </>
            )}
        </Card>
    );
}
