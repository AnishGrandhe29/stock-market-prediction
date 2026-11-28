'use client';
import { ReactNode } from 'react';
import { ArrowRight, Brain, CalendarClock, Globe2, Hand, LineChart, MoveVertical, Target, TrendingUp } from 'lucide-react';
import { Evaluation, fmt, Forecast, useApi } from '@/lib/api';
import { useMode } from '@/lib/mode';
import { ErrorBox, HoverCard, Skeleton } from '@/components/ui';

/* ------------------------------------------------------------------ helpers */

const gapWords = (pct: number) => {
    const a = Math.abs(pct);
    if (a < 0.0012) return { text: 'About flat', tone: 'text-ink' };
    const dir = pct > 0 ? 'higher' : 'lower';
    const tone = pct > 0 ? 'text-up' : 'text-down';
    return { text: a < 0.0035 ? `Slightly ${dir}` : `Clearly ${dir}`, tone };
};

const pct0 = (x: number) => `${Math.round(x * 100)}%`;

function Waffle({ value, color = 'bg-up', label }: { value: number; color?: string; label: string }) {
    const n = Math.round(value * 100);
    return (
        <div role="img" aria-label={label} className="grid grid-cols-10 gap-1 w-full max-w-[220px]">
            {Array.from({ length: 100 }, (_, i) => (
                <span key={i} className={`aspect-square rounded-[3px] ${i < n ? color : 'bg-raised'}`} />
            ))}
        </div>
    );
}

function Question({ icon, q, answer, tone, detail, foot }: { icon: ReactNode; q: string; answer: ReactNode; tone: string; detail: ReactNode; foot?: ReactNode }) {
    return (
        <section className="card p-6 flex flex-col">
            <div className="flex items-center gap-3 text-mute">
                <span className="w-10 h-10 rounded-full bg-raised grid place-items-center text-ink">{icon}</span>
                <h2 className="text-base font-medium">{q}</h2>
            </div>
            <div className={`text-3xl xl:text-[2.1rem] font-semibold mt-5 leading-tight ${tone}`}>{answer}</div>
            <div className="text-lg mt-2">{detail}</div>
            {foot && <div className="text-sm text-mute mt-auto pt-4">{foot}</div>}
        </section>
    );
}

function DetailedButton({ label = 'Show the detailed view' }: { label?: string }) {
    const { setMode } = useMode();
    return (
        <button type="button" onClick={() => { setMode('detailed'); window.scrollTo({ top: 0 }); }}
            className="inline-flex items-center gap-2 rounded-lg border border-line px-4 py-2 text-sm hover:bg-raised">
            {label} <ArrowRight size={15} />
        </button>
    );
}

/* ------------------------------------------------------------------ briefing */

export function SimpleBriefing() {
    const { data: f, error, loading, reload } = useApi<Forecast>('/api/forecast', 5 * 60_000);
    const { data: ev } = useApi<Evaluation>('/api/evaluation');
    if (error && !f) return <ErrorBox message={error} retry={reload} />;
    if (loading || !f) return <div className="space-y-5"><Skeleton className="h-28" /><div className="grid gap-5 md:grid-cols-2 xl:grid-cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-60" />)}</div></div>;

    const d = f.direction, p = f.plan;
    const g = gapWords(f.gap.pct);
    const confident = d.confidence >= d.edge_threshold;
    const trade = p.side != null;
    const dayAnswer = !confident ? 'Too close to call' : d.p_up >= 0.5 ? 'Likely to close up' : 'Likely to close down';
    const dayTone = !confident ? 'text-warn' : d.p_up >= 0.5 ? 'text-up' : 'text-down';
    const summary = `${g.text === 'About flat' ? 'NIFTY should open about flat' : `NIFTY should open ${g.text.toLowerCase()}`}, near ${fmt.pts(f.predicted_open)}. ${trade ? `The model sees a ${p.side === 'LONG' ? 'buying' : 'selling'} opportunity.` : 'The direction for the day is unclear, so the model suggests waiting.'}`;

    const movers = [...f.global_snapshot].filter((m) => m.value != null && m.key !== 'g_us10y')
        .sort((a, b) => Math.abs(b.value!) - Math.abs(a.value!)).slice(0, 3);
    const reasons = f.drivers.slice(0, 3);
    const m = ev?.report.metrics;
    const gapAcc = m?.gap.find((x) => x.model.startsWith('Ensemble'))?.directional_acc;
    const alwaysUp = m?.gap.find((x) => x.model.startsWith('Always'))?.directional_acc;

    return (
        <div className="space-y-5">
            <div>
                <div className="text-sm font-medium text-accent">NIFTY 50 outlook</div>
                <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight mt-1">{fmt.date(f.target_date)}</h1>
                <p className="text-mute mt-1.5">Based on the {fmt.date(f.as_of)} close and what world markets did overnight.</p>
            </div>

            <section className={`card p-6 sm:p-7 border-2 ${trade ? (p.side === 'LONG' ? 'border-up/50' : 'border-down/50') : 'border-warn/50'}`} aria-label="Summary">
                <div className="text-sm text-mute mb-2">In one sentence</div>
                <p className="text-xl sm:text-2xl font-medium leading-snug">{summary}</p>
            </section>

            <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-4">
                <Question icon={<TrendingUp size={18} />} q="Where will NIFTY open?" answer={g.text} tone={g.tone}
                    detail={<>Around <b className="num">{fmt.pts(f.predicted_open)}</b> <span className={`num ${g.tone}`}>({fmt.signed(f.gap.pts, 0)} pts)</span></>}
                    foot={<>Most likely between <span className="num">{fmt.pts(f.gap.lo_open)}</span> and <span className="num">{fmt.pts(f.gap.hi_open)}</span>. <HoverCard k="predictedOpen">How?</HoverCard></>} />
                <Question icon={<LineChart size={18} />} q="Which way will it close?" answer={dayAnswer} tone={dayTone}
                    detail={<><b className="num text-up">{pct0(d.p_up)}</b> chance up · <b className="num text-down">{pct0(1 - d.p_up)}</b> down</>}
                    foot={<>We only call a direction above <b>{pct0(d.edge_threshold)}</b>. <HoverCard k="edgeBar">Why?</HoverCard></>} />
                <Question icon={<MoveVertical size={18} />} q="How much will it move?" answer={<>About <span className="num">{fmt.pts(f.range.pts)}</span> points</>} tone="text-ink"
                    detail={<>High near <b className="num text-up">{fmt.pts(f.range.exp_high)}</b>, low near <b className="num text-down">{fmt.pts(f.range.exp_low)}</b></>}
                    foot={<>Distance between the day’s high and low. <HoverCard k="expectedRange">More</HoverCard></>} />
                <Question icon={trade ? <Target size={18} /> : <Hand size={18} />} q="Should I trade?"
                    answer={trade ? (p.side === 'LONG' ? 'Yes: buy bias' : 'Yes: sell bias') : 'No: wait'}
                    tone={trade ? (p.side === 'LONG' ? 'text-up' : 'text-down') : 'text-warn'}
                    detail={trade
                        ? <>Stop <b className="num text-down">{fmt.pts(p.stop!)}</b> · Target <b className="num text-up">{fmt.pts(p.target_1!)}</b></>
                        : <>No reliable edge today</>}
                    foot={trade
                        ? <>Always use the stop and risk only what you can afford to lose. <HoverCard k="tradePlan">More</HoverCard></>
                        : <>Waiting is also a decision: it avoids betting on a coin flip. <HoverCard k="noTrade">More</HoverCard></>} />
            </div>

            <section className="card p-6" aria-label="How the forecast was made">
                <h2 className="text-lg font-semibold mb-5">How we got this answer</h2>
                <div className="grid gap-4 lg:grid-cols-[1fr_auto_1fr_auto_1fr] items-stretch">
                    <Step n={1} icon={<Globe2 size={18} />} title="World markets moved overnight">
                        <ul className="space-y-1.5">
                            {movers.map((x) => (
                                <li key={x.key} className="flex justify-between gap-3"><span>{x.label}</span><span className={`num ${x.value! >= 0 ? 'text-up' : 'text-down'}`}>{fmt.pct(x.value!)}</span></li>
                            ))}
                        </ul>
                    </Step>
                    <Arrow />
                    <Step n={2} icon={<Brain size={18} />} title="The model weighed 39 signals">
                        <ul className="space-y-1.5">
                            {reasons.map((r) => (
                                <li key={r.feature} className="flex justify-between gap-3"><span className="truncate">{r.label}</span><span className={r.contribution_bps >= 0 ? 'text-up' : 'text-down'}>{r.contribution_bps >= 0 ? 'pushes up' : 'pushes down'}</span></li>
                            ))}
                        </ul>
                    </Step>
                    <Arrow />
                    <Step n={3} icon={<CalendarClock size={18} />} title="Forecast for the open">
                        <div className={`text-3xl font-semibold num ${g.tone}`}>{fmt.signed(f.gap.pts, 0)} pts</div>
                        <div className="text-mute mt-1">Open near <span className="num text-ink">{fmt.pts(f.predicted_open)}</span> from a close of <span className="num text-ink">{fmt.pts(f.prev_close)}</span></div>
                    </Step>
                </div>
            </section>

            {gapAcc != null && alwaysUp != null && (
                <section className="card p-6 flex flex-col md:flex-row md:items-center gap-6" aria-label="Reliability">
                    <Waffle value={gapAcc} label={`${Math.round(gapAcc * 100)} out of 100 days right`} />
                    <div>
                        <h2 className="text-lg font-semibold">How reliable is this?</h2>
                        <p className="text-xl mt-2">The opening direction was right on <b className="text-up">{Math.round(gapAcc * 100)} of every 100 days</b> it was tested on.</p>
                        <p className="text-mute mt-2">Simply guessing “up” every day gets {Math.round(alwaysUp * 100)}. Tested on {m!.n_test_days.toLocaleString()} trading days the model had never seen.</p>
                    </div>
                </section>
            )}

            <div className="flex justify-end"><DetailedButton label="See levels, trade plan and full detail" /></div>
        </div>
    );
}

function Step({ n, icon, title, children }: { n: number; icon: ReactNode; title: string; children: ReactNode }) {
    return (
        <div className="rounded-xl bg-raised p-5">
            <div className="flex items-center gap-3 mb-3">
                <span className="w-8 h-8 rounded-full bg-accent text-white grid place-items-center text-sm font-semibold">{n}</span>
                <span className="text-accent">{icon}</span>
                <span className="font-medium">{title}</span>
            </div>
            <div className="text-sm">{children}</div>
        </div>
    );
}

function Arrow() {
    return <div className="hidden lg:grid place-items-center text-mute" aria-hidden><ArrowRight size={22} /></div>;
}

/* ------------------------------------------------------------------ performance */

export function SimplePerformance() {
    const { data, error, reload } = useApi<Evaluation>('/api/evaluation');
    if (error) return <ErrorBox message={error} retry={reload} />;
    if (!data) return <div className="grid gap-5 md:grid-cols-3"><Skeleton className="h-80" /><Skeleton className="h-80" /><Skeleton className="h-80" /></div>;
    const m = data.report.metrics;
    const gap = m.gap.find((x) => x.model.startsWith('Ensemble'))!.directional_acc!;
    const up = m.gap.find((x) => x.model.startsWith('Always'))!.directional_acc!;
    const conf = m.cc_direction['acc_when_conf_0.6'];
    const share = m.cc_direction['share_of_days_conf_0.6'];
    const intra = m.intraday_direction_postopen.accuracy;
    const n = (x: number) => Math.round(x * 100);

    const items = [
        { title: 'Where it will open', verdict: 'Reliable', vtone: 'text-up bg-up/10', color: 'bg-up', v: gap,
          line: <>Right on <b>{n(gap)} of 100</b> days.</>, sub: `Guessing “up” every day: ${n(up)}. Even better on big gaps (${n(m.gap_big_moves.model_dir_acc)} of 100).` },
        { title: 'Which way it will close', verdict: 'Use when confident', vtone: 'text-warn bg-warn/10', color: 'bg-warn', v: conf,
          line: <>Right on <b>{n(conf)} of 100</b> confident days.</>, sub: `It is confident on ${n(share)} of 100 days; on the rest the app says “wait”.` },
        { title: 'Direction after 09:15', verdict: 'Not reliable', vtone: 'text-down bg-down/10', color: 'bg-down', v: intra,
          line: <>Right on <b>{n(intra)} of 100</b> days.</>, sub: 'About a coin flip, so the app never relies on it alone.' },
    ];

    return (
        <div className="space-y-5">
            <div>
                <div className="text-sm font-medium text-accent">Model performance</div>
                <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight mt-1">How good is it?</h1>
                <p className="text-mute mt-1.5 max-w-3xl">Tested on {m.n_test_days.toLocaleString()} trading days ({m.test_start.slice(0, 4)}–{m.test_end.slice(0, 4)}) that the model never saw while learning. Each square is one day out of 100.</p>
            </div>
            <div className="grid gap-5 md:grid-cols-3">
                {items.map((it) => (
                    <section key={it.title} className="card p-6">
                        <span className={`inline-block rounded-full px-3 py-1 text-xs font-semibold ${it.vtone}`}>{it.verdict}</span>
                        <h2 className="text-lg font-semibold mt-3">{it.title}</h2>
                        <div className="my-5"><Waffle value={it.v} color={it.color} label={`${n(it.v)} out of 100`} /></div>
                        <p className="text-xl">{it.line}</p>
                        <p className="text-mute text-sm mt-2">{it.sub}</p>
                    </section>
                ))}
            </div>
            <section className="card p-6">
                <h2 className="text-lg font-semibold">What this means</h2>
                <p className="text-lg mt-2">Use the app for the <b>opening gap</b> and the <b>expected range</b>. Treat the day direction as a hint only when it is confident, and never trade the move after 09:15 on the model alone.</p>
            </section>
            <div className="flex justify-end"><DetailedButton label="See charts, baselines and the back-test" /></div>
        </div>
    );
}
