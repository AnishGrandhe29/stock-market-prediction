import { Card } from '@/components/ui';

const STEPS = [
    ['1. Data', 'Daily history from 2008 for NIFTY 50, Bank Nifty, India VIX, USD/INR, Brent, gold, S&P 500, Nasdaq, US VIX, dollar index, US 10Y yield, Nikkei, Hang Seng and S&P futures (Yahoo Finance, cached locally).'],
    ['2. Leakage-safe alignment', 'For trading day t, NIFTY-side inputs end at the close of t-1. Global series use the latest bar dated strictly before t (the US close happens before the Indian open). Normalisation statistics come from the training window only.'],
    ['3. Features', '~48 inputs: overnight global returns, trend and momentum (RSI, MACD, moving-average distance), realised vs implied volatility, previous-session structure, Bank Nifty relative strength, calendar effects.'],
    ['4. Models', 'Ridge + gradient boosting ensemble for the opening gap; quantile boosting for 80% intervals; logistic + boosting blend for direction probabilities; HAR-style ridge for the day range. Small, heavily regularised models on purpose.'],
    ['5. Validation', 'Expanding-window walk-forward from 2013, refit quarterly. Compared against a zero-gap guess and an S&P-futures beta baseline on identical days. Calibration, interval coverage and an after-cost backtest are reported.'],
    ['6. Trader outputs', 'Predicted open and gap with interval, day direction probability, expected high/low, pivots, regime, a gated trade plan with stop and targets, and a 09:15 update using the real opening price.'],
];

const LIMITS = [
    'GIFT Nifty is not a free data feed. S&P 500 futures and other global closes act as the overnight proxy, so this is not a GIFT-Nifty-driven model. Plugging in a real GIFT Nifty feed is the most valuable upgrade.',
    'Intraday direction after the open is close to a coin flip in testing. The plan says NO TRADE unless close-to-close confidence clears the validated threshold.',
    'Daily bars cannot model intraday paths, so stop/target levels are volatility-scaled estimates, not guarantees.',
    'News sentiment uses a simple lexicon and is shown as context only; it is not a model input because no point-in-time headline history exists to train on without lookahead.',
    'Index opening prices come from Yahoo Finance and may differ from the official first-tick open, especially in earlier years. Open-to-close backtest figures (including the large loss of an always-long open-to-close strategy) are sensitive to this and should be treated as indicative.',
    'Past walk-forward accuracy does not guarantee future results. Accuracy has declined since 2024; watch the live track record.',
];

export default function Methodology() {
    return (
        <div className="space-y-4 max-w-4xl">
            <div>
                <div className="label">How it works</div>
                <h1 className="text-2xl font-semibold">Methodology & limitations</h1>
            </div>
            <Card title="Pipeline">
                <ol className="space-y-4">
                    {STEPS.map(([t, d]) => (
                        <li key={t}><div className="font-medium">{t}</div><p className="text-sm text-mute mt-0.5">{d}</p></li>
                    ))}
                </ol>
            </Card>
            <Card title="Known limitations">
                <ul className="space-y-3 list-disc pl-5 text-sm text-mute">
                    {LIMITS.map((l) => <li key={l}>{l}</li>)}
                </ul>
            </Card>
            <Card title="Reading the briefing">
                <dl className="grid sm:grid-cols-2 gap-4 text-sm">
                    <div><dt className="font-medium">Predicted open</dt><dd className="text-mute">Previous close × (1 + expected gap). Strongest part of the model.</dd></div>
                    <div><dt className="font-medium">Day direction</dt><dd className="text-mute">Probability the close ends above the previous close. Includes the gap, so it is partly driven by it.</dd></div>
                    <div><dt className="font-medium">Confidence threshold</dt><dd className="text-mute">The probability above which testing showed a usable edge (56%). Below it the plan is NO TRADE.</dd></div>
                    <div><dt className="font-medium">Drivers</dt><dd className="text-mute">Exact per-feature contributions from the linear gap model, in basis points.</dd></div>
                </dl>
            </Card>
        </div>
    );
}
