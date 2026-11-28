// Plain-language explanations shown in hover cards and on the "How it works" glossary.
export type Term = { term: string; short: string; body: string; read?: string };

export const GLOSSARY = {
    predictedOpen: {
        term: 'Predicted open',
        short: 'Where NIFTY is expected to open at 09:15.',
        body: 'Previous close × (1 + expected gap). It is driven mostly by what US and Asian markets did overnight.',
        read: 'This is the model’s strongest output: the gap direction was right 73% of the time in testing (vs 66% for always guessing up).',
    },
    gap: {
        term: 'Gap',
        short: 'Difference between today’s open and yesterday’s close.',
        body: 'A gap-up means NIFTY opens above the previous close, a gap-down below it. Under ±0.12% is treated as a flat open.',
    },
    likelyOpenRange: {
        term: 'Likely open range',
        short: 'The band the open should land in 4 times out of 5.',
        body: 'An 80% prediction interval. In testing the real open fell inside it 74% of the time, so treat it as slightly too narrow.',
    },
    pGapUp: {
        term: 'Chance of gap-up',
        short: 'Probability the open is above yesterday’s close.',
        body: 'Derived from the predicted gap and its uncertainty. Roughly two out of three NIFTY sessions open higher, so values near 66% carry little information.',
    },
    dayDirection: {
        term: 'Day direction',
        short: 'Probability today closes above yesterday’s close.',
        body: 'Includes the opening gap, so a strong gap-up forecast pushes it higher. The bar shows up vs down probability.',
        read: 'Only act on it above the edge bar. At 60%+ confidence it was right 67% of the time, but only 39% of days reach that.',
    },
    confidence: {
        term: 'Confidence',
        short: 'How far the probability is from a coin flip.',
        body: 'The larger of P(up) and P(down). 50% means no idea; 60% means the model leans clearly one way.',
    },
    edgeBar: {
        term: 'Edge bar (56%)',
        short: 'Minimum confidence before the plan suggests a trade.',
        body: 'Below 56% the model showed no reliable advantage in testing, so the plan says NO TRADE. It protects you from acting on noise.',
    },
    hitRate: {
        term: 'Hit-rate at this level',
        short: 'How often past calls at this confidence were right.',
        body: 'Measured out-of-sample over 2013–2026. It tells you what today’s probability has actually been worth historically.',
    },
    expectedRange: {
        term: 'Expected range',
        short: 'Likely distance between today’s high and low.',
        body: 'From a volatility model using recent price swings and India VIX. Use it to size stops and to judge whether a move is unusual.',
        read: 'In testing it beat a simple ATR estimate by about 5 basis points of error.',
    },
    likelyHighLow: {
        term: 'Likely high / low',
        short: 'Predicted open ± half the expected range.',
        body: 'A rough guide for where the day may top out or bottom out. Real days are often lopsided, so treat these as zones, not exact prices.',
    },
    regime: {
        term: 'Market mood',
        short: 'The broad backdrop: uptrend, downtrend, range-bound or stress.',
        body: 'Based on price versus its 50- and 200-day averages and on India VIX. It changes how aggressive you should be, not the forecast itself.',
    },
    indiaVix: {
        term: 'India VIX',
        short: 'The market’s fear gauge for NIFTY.',
        body: 'Implied volatility from NIFTY options. Higher means traders expect bigger swings. The z-score compares it with the last 60 days.',
    },
    pivots: {
        term: 'Pivot levels',
        short: 'Support and resistance from yesterday’s high, low and close.',
        body: 'Pivot (P) is the average of high, low and close. R1–R3 are resistance above it, S1–S3 support below. Many traders watch them, which is why price often reacts there.',
    },
    resistance: {
        term: 'Resistance (R1–R3)',
        short: 'Levels above price where selling often appears.',
        body: 'R1 is the nearest. A clean break above a resistance level often turns it into support.',
    },
    support: {
        term: 'Support (S1–S3)',
        short: 'Levels below price where buying often appears.',
        body: 'S1 is the nearest. A clean break below a support level often turns it into resistance.',
    },
    distance: {
        term: 'Distance',
        short: 'Points between a level and the predicted open.',
        body: 'Positive means the level sits above the predicted open, negative below. Compare it with the expected range to see which levels are reachable today.',
    },
    tradePlan: {
        term: 'Trade plan',
        short: 'What the model suggests doing, if anything.',
        body: 'A long or short bias is only issued when day-direction confidence clears the 56% edge bar. Entry, stop and targets are scaled from the expected range.',
    },
    noTrade: {
        term: 'NO TRADE',
        short: 'The model sees no reliable edge today.',
        body: 'Not a prediction that nothing will happen, just that the forecast is not strong enough to bet on. Waiting is a position too.',
    },
    entryZone: { term: 'Entry zone', short: 'Price band to enter around the open.', body: 'Predicted open ± 10% of the expected range.' },
    stop: { term: 'Stop', short: 'Exit price if the trade goes wrong.', body: 'About 45% of the expected range away from entry. Never move it further away once in a trade.' },
    targets: { term: 'Targets', short: 'Where to take profit.', body: 'T1 at half the expected range, T2 at 90% of it. Many traders book part at T1 and trail the rest.' },
    riskReward: { term: 'Risk : reward', short: 'Reward to T1 divided by risk to the stop.', body: 'Above 1 means the potential gain is bigger than the potential loss.' },
    positionSize: {
        term: 'Position size',
        short: 'How many units to trade so a stop-out costs only your chosen risk.',
        body: 'Units = (capital × risk %) ÷ stop distance in points. Risking 1% or less per trade is a common rule.',
    },
    postOpen: {
        term: '09:15 update',
        short: 'Re-check the call once the real open is known.',
        body: 'Enter the actual opening price; a second model that also sees the real gap updates the intraday probability and range.',
        read: 'Intraday direction is close to a coin flip in testing, so use it as a tiebreaker, not a signal.',
    },
    drivers: {
        term: 'Drivers',
        short: 'Which inputs pushed the gap forecast up or down.',
        body: 'Exact contributions from the linear part of the gap model, in basis points. Green pushes the open higher, red lower. They add up to that model’s forecast.',
    },
    bps: { term: 'Basis point (bp)', short: '0.01%.', body: '100 bps = 1%. On NIFTY near 23,000, 10 bps is about 23 points.' },
    overnight: {
        term: 'Overnight markets',
        short: 'Moves in global markets since India last closed.',
        body: 'US indices, futures, Asia, the dollar, oil and gold. The US close explains most of NIFTY’s opening gap.',
    },
    news: {
        term: 'News mood',
        short: 'Tone of today’s market headlines.',
        body: 'A simple word-based score over Google News headlines. Shown for context only: it is not a model input, because there is no reliable headline history to train on without peeking at the future.',
    },
    walkForward: {
        term: 'Walk-forward test',
        short: 'Testing the model only on days it had never seen.',
        body: 'The model is retrained every quarter on past data only and scored on the next quarter. Repeated from 2013 to today: 3,366 test days.',
    },
    baseline: {
        term: 'Baseline',
        short: 'A simple rule the model must beat to be useful.',
        body: 'Always gap-up (right 66% of the time), zero gap, and a one-line rule using S&P 500 futures. Beating these is the real test.',
    },
    mae: { term: 'MAE', short: 'Average size of the miss.', body: 'Mean absolute error between predicted and actual gap, in basis points. Lower is better.' },
    calibration: {
        term: 'Calibration',
        short: 'Do the probabilities mean what they say?',
        body: 'If the model says 60% on 100 days, about 60 of them should go up. Bars that match mean the probabilities can be trusted at face value.',
    },
    coverage: { term: 'Interval coverage', short: 'How often reality landed inside the likely range.', body: 'Target is 80%. Lower means the ranges are too narrow.' },
    sharpe: { term: 'Sharpe ratio', short: 'Return per unit of risk, per year.', body: 'Above 1 is good for a trading strategy; around 0.4 is weak and easily erased by slippage.' },
    drawdown: { term: 'Max drawdown', short: 'Worst peak-to-trough loss.', body: 'The deepest fall from a high before recovering. Shows how painful the strategy would have been to hold.' },
    trackRecord: {
        term: 'Live track record',
        short: 'Every real forecast, scored after the session.',
        body: 'Forecasts are saved before the open and checked against what actually happened. This is the honest test going forward.',
    },
} satisfies Record<string, Term>;

export type TermKey = keyof typeof GLOSSARY;
