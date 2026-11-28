'use client';
import { useEffect, useMemo, useState } from 'react';
import { Brain, Database, Globe2, Search, ShieldCheck } from 'lucide-react';
import { GLOSSARY, TermKey } from '@/lib/glossary';
import { Card, Disclosure, PageHeader } from '@/components/ui';

const STEPS = [
    {
        Icon: Database, title: 'Collect', line: '19 years of daily data from 14 markets.',
        more: 'NIFTY 50, Bank Nifty and India VIX, plus S&P 500, Nasdaq, US VIX, S&P futures, dollar index, US 10-year yield, USD/INR, Brent, gold, Nikkei and Hang Seng, from 2008 to today (Yahoo Finance, cached locally).',
    },
    {
        Icon: Globe2, title: 'Align', line: 'Only information available before 09:15 is used.',
        more: 'For each trading day, Indian inputs stop at the previous close and global inputs use the latest bar dated before that day. An automated test shocks all future data and checks the inputs do not change, so the model cannot peek at the answer.',
    },
    {
        Icon: Brain, title: 'Predict', line: '39 inputs feed five small, focused models.',
        more: 'Ridge regression plus gradient boosting for the gap; quantile boosting for the likely range; logistic regression plus boosting for direction probabilities; a volatility model for the day range; and a post-open model that also sees the real opening gap. Small models on purpose: market data is noisy and large networks overfit it.',
    },
    {
        Icon: ShieldCheck, title: 'Check', line: 'Tested on 3,366 days it never saw, against simple rules.',
        more: 'Retrained every quarter on the past only, scored on the next quarter, from 2013 to today. Compared with always-gap-up, zero-gap and an S&P-futures rule on the same days. Probability calibration, range coverage and an after-cost back-test are all on the Performance page.',
    },
];

const FAQ = [
    ['Is this financial advice?', 'No. It is a research project that estimates probabilities. Markets can and do move against well-founded forecasts. Size positions so that being wrong is affordable.'],
    ['Why does it say NO TRADE so often?', 'Because most days the direction forecast is not strong enough. Testing showed no reliable edge below 56% confidence, so the app stays quiet rather than pushing low-quality signals.'],
    ['Does it use GIFT Nifty?', 'Not directly: there is no free GIFT Nifty data feed. S&P 500 futures and the US close act as the overnight proxy. A real GIFT Nifty feed is the most valuable future upgrade.'],
    ['How accurate is the predicted open?', 'The gap direction was right 73% of the time in testing, versus 66% for always guessing up, and 81% on gaps larger than 0.3%. The average miss was about 32 basis points (roughly 70 points).'],
    ['Can I use it for intraday trading?', 'Only with care. Direction after the open was close to a coin flip in testing. The opening gap and expected range are the useful parts for intraday risk planning.'],
    ['Why did accuracy drop recently?', 'Since 2024 more of the overnight move seems to be priced in before India opens. Watch the live track record to see how it does from here.'],
];

const LIMITS = [
    'No free GIFT Nifty feed: US futures are the overnight proxy.',
    'Index opening prices from Yahoo can differ slightly from the official first tick.',
    'Daily data cannot model the intraday path; stops and targets are volatility-scaled estimates.',
    'News mood is shown for context only and is not a model input.',
    'Past results do not guarantee future ones; accuracy has softened since 2024.',
];

export default function HowItWorks() {
    const [q, setQ] = useState('');
    const [all, setAll] = useState(false);
    useEffect(() => {
        const h = window.location.hash;
        if (h.startsWith('#term-')) {
            setAll(true);
            setTimeout(() => document.querySelector(h)?.scrollIntoView({ block: 'center' }), 50);
        }
    }, []);
    const terms = useMemo(() => {
        const s = q.trim().toLowerCase();
        return (Object.entries(GLOSSARY) as [TermKey, (typeof GLOSSARY)[TermKey]][])
            .filter(([, t]) => !s || `${t.term} ${t.short} ${t.body}`.toLowerCase().includes(s))
            .sort((a, b) => a[1].term.localeCompare(b[1].term));
    }, [q]);

    return (
        <div>
            <PageHeader eyebrow="How it works" title="From overnight markets to a 09:15 game plan"
                sub="Every evening the model reads what global markets did after India closed, compares it with 19 years of history, and estimates where NIFTY will open, which way it may close and how far it may move." />

            <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-4">
                {STEPS.map(({ Icon, title, line, more }, i) => (
                    <section key={title} className="card p-5">
                        <div className="flex items-center gap-3">
                            <span className="w-9 h-9 rounded-full bg-accent/15 text-accent grid place-items-center"><Icon size={18} /></span>
                            <span className="text-xs text-mute">Step {i + 1}</span>
                        </div>
                        <h2 className="text-lg font-semibold mt-3">{title}</h2>
                        <p className="text-sm text-mute mt-1">{line}</p>
                        <div className="mt-2"><Disclosure title={<span className="text-xs text-accent">Details</span>}><p className="text-sm text-mute leading-relaxed">{more}</p></Disclosure></div>
                    </section>
                ))}
            </div>

            <Card title="Reading the briefing in 30 seconds" className="mt-5">
                <ol className="grid gap-5 md:grid-cols-3 text-sm">
                    {[
                        ['Start with the action', 'NO TRADE means the model has no reliable edge today. LONG or SHORT BIAS comes with entry, stop and targets.'],
                        ['Check the open and range', 'The predicted open and its likely band tell you where the day should start; the expected range tells you how far it may travel.'],
                        ['Use levels for risk', 'Key levels within the likely range are the ones that matter today. Faded levels are probably out of reach.'],
                    ].map(([h, b], i) => (
                        <li key={h} className="flex gap-3">
                            <span className="num text-2xl font-semibold text-accent">{i + 1}</span>
                            <div><div className="font-medium">{h}</div><p className="text-mute mt-1">{b}</p></div>
                        </li>
                    ))}
                </ol>
            </Card>

            <div className="grid gap-5 lg:grid-cols-12 mt-5">
                <Card title="Common questions" className="lg:col-span-7">
                    {FAQ.map(([qq, a]) => (
                        <Disclosure key={qq} title={qq}><p className="text-sm text-mute leading-relaxed">{a}</p></Disclosure>
                    ))}
                </Card>
                <Card title="Known limitations" className="lg:col-span-5">
                    <ul className="space-y-2.5 text-sm text-mute list-disc pl-5">
                        {LIMITS.map((l) => <li key={l}>{l}</li>)}
                    </ul>
                </Card>
            </div>

            <section id="glossary" className="card p-5 mt-5">
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                    <h2 className="text-sm font-semibold">Glossary</h2>
                    <label className="relative">
                        <span className="sr-only">Search terms</span>
                        <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-mute" />
                        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search terms"
                            className="bg-raised border border-line rounded-md pl-8 pr-3 py-1.5 text-sm w-56" />
                    </label>
                </div>
                <dl className="grid gap-x-8 md:grid-cols-2">
                    {(all || q ? terms : terms.slice(0, 8)).map(([k, t]) => (
                        <div key={k} id={`term-${k}`} className="term py-3 border-t border-line/70 px-2 -mx-2 rounded-md">
                            <dt className="font-medium text-sm">{t.term}</dt>
                            <dd className="text-sm text-ink mt-0.5">{t.short}</dd>
                            <dd className="text-xs text-mute mt-1 leading-relaxed">{t.body}</dd>
                        </div>
                    ))}
                    {!terms.length && <p className="text-sm text-mute">No matching terms.</p>}
                </dl>
                {!q && terms.length > 8 && (
                    <button type="button" onClick={() => setAll(!all)} className="mt-3 text-sm text-accent hover:underline">
                        {all ? 'Show fewer' : `Show all ${terms.length} terms`}
                    </button>
                )}
            </section>
        </div>
    );
}
