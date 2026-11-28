'use client';
import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { fmt, Forecast, News, tone, useApi } from '@/lib/api';
import { BackLink, Badge, Card, ErrorBox, HoverCard, PageHeader, Skeleton } from '@/components/ui';

const CALENDAR = new Set(['dow', 'is_monday', 'month_end', 'month']);
const unusual = (z: number) => {
    const a = Math.abs(z);
    return a >= 2 ? 'very unusual' : a >= 1 ? 'unusual' : a >= 0.5 ? 'slightly unusual' : 'normal';
};

export default function Why() {
    const { data: f, error, reload } = useApi<Forecast>('/api/forecast');
    const { data: news } = useApi<News>('/api/news');
    if (error && !f) return <ErrorBox message={error} retry={reload} />;
    if (!f) return <div className="space-y-5"><Skeleton className="h-20" /><Skeleton className="h-96" /></div>;

    const total = f.drivers.reduce((s, d) => s + d.contribution_bps, 0);
    const isYield = (k: string) => k === 'g_us10y';

    return (
        <div>
            <BackLink href="/">Back to briefing</BackLink>
            <PageHeader eyebrow="Forecast breakdown" title={<>Why the model expects a {f.gap.bucket.toLowerCase()}</>}
                sub={<>The predicted gap is <b className={`num ${tone(f.gap.pct)}`}>{fmt.pct(f.gap.pct)}</b> ({fmt.signed(f.gap.pts, 0)} points). Below is what pushed it there, what happened in global markets overnight, and today’s headlines.</>} />

            <div className="grid gap-5 lg:grid-cols-12">
                <Card title="What moved the forecast" term="drivers" className="lg:col-span-7">
                    <div className="h-80">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={f.drivers} layout="vertical" margin={{ left: 0, right: 16 }}>
                                <XAxis type="number" tick={{ fill: 'rgb(var(--mute))', fontSize: 11 }} stroke="rgb(var(--line))" unit=" bp" />
                                <YAxis type="category" dataKey="label" width={180} tick={{ fill: 'rgb(var(--ink))', fontSize: 12 }} stroke="rgb(var(--line))" />
                                <Tooltip cursor={{ fill: 'rgb(var(--raised))' }} contentStyle={{ background: 'rgb(var(--panel))', border: '1px solid rgb(var(--line))', borderRadius: 8 }}
                                    formatter={(v: number) => [`${v > 0 ? '+' : ''}${v.toFixed(1)} bps`, 'Push on the gap']} />
                                <ReferenceLine x={0} stroke="rgb(var(--mute))" />
                                <Bar dataKey="contribution_bps" radius={4} isAnimationActive={false}>
                                    {f.drivers.map((x) => <Cell key={x.feature} fill={x.contribution_bps >= 0 ? 'rgb(var(--up))' : 'rgb(var(--down))'} />)}
                                </Bar>
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                    <p className="text-xs text-mute mt-2">
                        The top {f.drivers.length} inputs add up to <b className={`num ${tone(total)}`}>{total > 0 ? '+' : ''}{total.toFixed(1)} bps</b>. The final forecast averages this linear view with a gradient-boosting model, so the totals differ slightly. <HoverCard k="bps">What is a bp?</HoverCard>
                    </p>
                </Card>

                <Card title="Reading each driver" className="lg:col-span-5">
                    <ul className="divide-y divide-line/70">
                        {f.drivers.map((d) => (
                            <li key={d.feature} className="py-2.5 flex items-center justify-between gap-3 text-sm">
                                <div className="min-w-0">
                                    <div className="truncate">{d.label}</div>
                                    <div className="text-xs text-mute">{CALENDAR.has(d.feature) ? 'Calendar effect for this day' : <>Today is {unusual(d.z)} ({d.z > 0 ? '+' : ''}{d.z.toFixed(1)}σ vs history)</>}</div>
                                </div>
                                <Badge kind={d.contribution_bps >= 0 ? 'up' : 'down'}>{d.contribution_bps >= 0 ? 'Pushes up' : 'Pushes down'}</Badge>
                            </li>
                        ))}
                    </ul>
                    <p className="text-xs text-mute mt-3">σ (sigma) shows how far today’s value is from its usual level. Bigger and more unusual inputs move the forecast more.</p>
                </Card>

                <section id="markets" className="lg:col-span-7">
                    <Card title="Overnight markets" term="overnight">
                        <div className="grid sm:grid-cols-2 gap-x-8">
                            {f.global_snapshot.map((g) => (
                                <div key={g.key} className="flex justify-between py-2 text-sm border-b border-line/70">
                                    <span className="text-mute">{g.label}</span>
                                    <span className={`num ${g.value == null ? 'text-mute' : isYield(g.key) ? '' : tone(g.value)}`}>
                                        {g.value == null ? 'n/a' : isYield(g.key) ? `${fmt.signed(g.value * 100, 1)} bps` : fmt.pct(g.value)}
                                    </span>
                                </div>
                            ))}
                        </div>
                        <p className="text-xs text-mute mt-3">Moves since India last closed. The US close (S&amp;P 500, Nasdaq) carries most of the signal for the NIFTY open; Asia, currency and commodities add little.</p>
                    </Card>
                </section>

                <section id="news" className="lg:col-span-5">
                    <Card title="Headlines" term="news" right={news && <Badge kind={news.label === 'Bullish' ? 'up' : news.label === 'Bearish' ? 'down' : 'neutral'}>{news.label}</Badge>}>
                        {!news ? <Skeleton className="h-40" /> : (
                            <ul className="space-y-3 max-h-[28rem] overflow-auto pr-1">
                                {news.headlines.map((h) => (
                                    <li key={h.title} className="text-sm flex gap-2">
                                        <span className={`mt-1.5 w-1.5 h-1.5 rounded-full shrink-0 ${h.score > 0 ? 'bg-up' : h.score < 0 ? 'bg-down' : 'bg-mute'}`} />
                                        <a href={h.link} target="_blank" rel="noreferrer" className="hover:text-accent">{h.title}<span className="text-mute text-xs"> · {h.source}</span></a>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </Card>
                </section>
            </div>
        </div>
    );
}
