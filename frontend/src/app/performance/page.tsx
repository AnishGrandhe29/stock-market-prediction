'use client';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Bar, BarChart, ReferenceLine } from 'recharts';
import { Evaluation, fmt, TrackRow, useApi } from '@/lib/api';
import { Badge, Card, ErrorBox, Skeleton, Stat } from '@/components/ui';

const axis = { tick: { fill: 'rgb(var(--mute))', fontSize: 11 }, stroke: 'rgb(var(--line))' };
const tip = { contentStyle: { background: 'rgb(var(--panel))', border: '1px solid rgb(var(--line))', borderRadius: 8 } };
const pc = (n: number | null | undefined, d = 1) => (n == null ? '—' : `${(n * 100).toFixed(d)}%`);

export default function Performance() {
    const { data, error, reload } = useApi<Evaluation>('/api/evaluation');
    const { data: track } = useApi<TrackRow[]>('/api/track-record');
    if (error) return <ErrorBox message={error} retry={reload} />;
    if (!data) return <div className="grid gap-4 md:grid-cols-3"><Skeleton className="h-40" /><Skeleton className="h-40" /><Skeleton className="h-40" /></div>;
    const m = data.report.metrics;
    const bt = data.report.backtest;
    const prod = m.gap.find((g) => g.model.startsWith('Ensemble'))!;
    const base = m.gap.find((g) => g.model.startsWith('US-futures'))!;
    const alwaysUp = m.gap.find((g) => g.model.startsWith('Always'))!;
    const zero = m.gap[0];
    const scored = (track ?? []).filter((t) => t.gap_correct != null);

    return (
        <div className="space-y-4">
            <div>
                <div className="label">Walk-forward, out-of-sample</div>
                <h1 className="text-2xl font-semibold">How good is the model, honestly?</h1>
                <p className="text-sm text-mute mt-1 max-w-3xl">
                    Every figure below comes from {m.n_test_days.toLocaleString()} trading days ({m.test_start} → {m.test_end}) where the model was refitted quarterly on strictly earlier data only. Baselines are scored on the same days.
                </p>
            </div>

            <div className="grid gap-4 md:grid-cols-4">
                <Card><Stat label="Gap direction accuracy" value={pc(prod.directional_acc)} sub={`Always-gap-up ${pc(alwaysUp.directional_acc)} · US-futures baseline ${pc(base.directional_acc)}`} tone="text-up" /></Card>
                <Card><Stat label="Gap error (MAE)" value={`${prod.mae_bps!.toFixed(1)} bps`} sub={`Zero-gap guess ${zero.mae_bps!.toFixed(1)} bps`} /></Card>
                <Card><Stat label="Day direction (conf ≥ 60%)" value={pc(m.cc_direction['acc_when_conf_0.6'])} sub={`on ${pc(m.cc_direction['share_of_days_conf_0.6'], 0)} of days · overall ${pc(m.cc_direction.accuracy)}`} /></Card>
                <Card><Stat label="Intraday after open" value={pc(m.intraday_direction_postopen.accuracy)} sub={`Coin-flip level (base rate ${pc(m.intraday_direction_postopen.base_rate_up)}). No reliable edge.`} tone="text-warn" /></Card>
            </div>

            <Card title="Opening-gap model vs baselines">
                <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                        <thead><tr className="text-left label"><th className="py-2">Model</th><th>MAE (bps)</th><th>RMSE (bps)</th><th>Direction</th><th>Correlation</th></tr></thead>
                        <tbody className="num">
                            {m.gap.map((g) => (
                                <tr key={g.model} className={`border-t border-line ${g.model.startsWith('Ensemble') ? 'text-accent font-semibold' : ''}`}>
                                    <td className="py-2 font-sans">{g.model}</td><td>{g.mae_bps == null ? '—' : g.mae_bps.toFixed(1)}</td><td>{g.rmse_bps == null ? '—' : g.rmse_bps.toFixed(1)}</td>
                                    <td>{pc(g.directional_acc)}</td><td>{g.corr == null ? '—' : g.corr.toFixed(3)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
                <p className="text-xs text-mute mt-3">80% prediction intervals contain the realised gap {pc(m.gap_interval_coverage_80)} of the time (target 80%). About 66% of NIFTY gaps are positive, so always guessing gap-up already scores 66%. On gaps larger than 30 bps the model is right {pc(m.gap_big_moves.model_dir_acc)} of the time vs {pc(m.gap_big_moves.always_up_acc)} for always-up. The edge over the simple US-futures baseline is small; most of the predictability is the overnight global move.</p>
            </Card>

            <div className="grid gap-4 lg:grid-cols-2">
                <Card title="Probability calibration (day direction)">
                    <div className="h-64">
                        <ResponsiveContainer>
                            <BarChart data={m.calibration_cc.map((c) => ({ bin: c.bin, Predicted: c.predicted * 100, Realised: c.realised * 100, n: c.n }))}>
                                <CartesianGrid stroke="rgb(var(--line))" vertical={false} />
                                <XAxis dataKey="bin" {...axis} /><YAxis domain={[0, 100]} {...axis} unit="%" />
                                <Tooltip {...tip} formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend />
                                <Bar isAnimationActive={false} dataKey="Predicted" fill="rgb(var(--mute))" radius={3} /><Bar isAnimationActive={false} dataKey="Realised" fill="rgb(var(--accent))" radius={3} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                    <p className="text-xs text-mute">When the model says 66% up, the market closed up ~66% of the time — probabilities are trustworthy, not just rankings.</p>
                </Card>
                <Card title="Accuracy by year">
                    <div className="h-64">
                        <ResponsiveContainer>
                            <LineChart data={m.by_year.map((y) => ({ year: y.year, 'Gap direction': y.gap_dir_acc * 100, 'Day direction': y.cc_dir_acc * 100 }))}>
                                <CartesianGrid stroke="rgb(var(--line))" vertical={false} />
                                <XAxis dataKey="year" {...axis} /><YAxis domain={[40, 90]} {...axis} unit="%" />
                                <ReferenceLine y={50} stroke="rgb(var(--mute))" strokeDasharray="4 4" />
                                <Tooltip {...tip} formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend />
                                <Line isAnimationActive={false} dataKey="Gap direction" stroke="rgb(var(--up))" dot={false} strokeWidth={2} />
                                <Line isAnimationActive={false} dataKey="Day direction" stroke="rgb(var(--accent))" dot={false} strokeWidth={2} />
                            </LineChart>
                        </ResponsiveContainer>
                    </div>
                    <p className="text-xs text-mute">Accuracy has softened since 2024 — consistent with a market where global cues are partly priced in earlier (e.g. via GIFT Nifty).</p>
                </Card>
            </div>

            <Card title="Rule-based backtest: enter at open, exit at close, only when confident" right={<Badge kind="warn">after {data.report.cost_bps} bps costs</Badge>}>
                <div className="h-72">
                    <ResponsiveContainer>
                        <LineChart data={data.equity}>
                            <CartesianGrid stroke="rgb(var(--line))" vertical={false} />
                            <XAxis dataKey="date" {...axis} ticks={data.equity.filter((r, i, a) => i === 0 || r.date.slice(0, 4) !== a[i - 1].date.slice(0, 4)).map((r) => r.date)} tickFormatter={(d) => d.slice(0, 4)} /><YAxis scale="log" domain={['auto', 'auto']} {...axis} tickFormatter={(v) => v.toFixed(1) + 'x'} />
                            <Tooltip {...tip} formatter={(v: number) => v.toFixed(2) + 'x'} /><Legend />
                            <Line isAnimationActive={false} dataKey="model_pre_open" name="Model (pre-open signal)" stroke="rgb(var(--accent))" dot={false} strokeWidth={2} />
                            <Line isAnimationActive={false} dataKey="model_post_open" name="Model (post-open signal)" stroke="rgb(var(--up))" dot={false} strokeWidth={2} />
                            <Line isAnimationActive={false} dataKey="always_long" name="Always long open→close" stroke="rgb(var(--down))" dot={false} strokeWidth={1.5} />
                        </LineChart>
                    </ResponsiveContainer>
                </div>
                <div className="grid sm:grid-cols-3 gap-4 mt-4">
                    {Object.entries(bt).map(([k, s]) => (
                        <div key={k} className="bg-raised rounded-lg p-3 text-sm">
                            <div className="label mb-1">{k.replace(/_/g, ' ')}</div>
                            <div className="num">Return {pc(s.total_return, 0)} · Sharpe {s.sharpe.toFixed(2)}</div>
                            <div className="num text-mute text-xs">Max DD {pc(s.max_drawdown, 0)} · {s.trades} trades · win {pc(s.win_rate)}</div>
                        </div>
                    ))}
                </div>
                <p className="text-xs text-mute mt-3">Intraday edge is thin (≈ 0.3–0.4 Sharpe) and would not survive realistic slippage in thin markets. The model’s real value is the pre-open gap and range, not intraday scalping.</p>
            </Card>

            <Card title={`Live track record (${scored.length} scored forecasts)`}>
                {!track?.length ? <p className="text-sm text-mute">Forecasts are logged each time the briefing is generated and scored after the session. Check back after the next market close.</p> : (
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm num">
                            <thead className="label text-left"><tr><th className="py-2">Date</th><th>Pred. open</th><th>Actual open</th><th>Pred. gap</th><th>P(up)</th><th>Close</th><th>Gap ✓</th><th>Day ✓</th></tr></thead>
                            <tbody>
                                {track.map((t) => (
                                    <tr key={t.date} className="border-t border-line">
                                        <td className="py-1.5 font-sans">{t.date}</td><td>{fmt.pts(t.pred_open)}</td><td>{t.actual_open ? fmt.pts(t.actual_open) : '—'}</td>
                                        <td>{fmt.pct(t.pred_gap_pct)}</td><td>{pc(t.p_up, 0)}</td><td>{t.actual_close ? fmt.pts(t.actual_close) : 'pending'}</td>
                                        <td>{t.gap_correct == null ? '' : t.gap_correct ? '✅' : '❌'}</td><td>{t.direction_correct == null ? '' : t.direction_correct ? '✅' : '❌'}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </Card>
        </div>
    );
}
