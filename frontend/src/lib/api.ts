'use client';
import { useCallback, useEffect, useState } from 'react';

export type Driver = { feature: string; label: string; value: number | null; z: number; contribution_bps: number; effect: 'bullish' | 'bearish' };
export type Forecast = {
    generated_at: string; as_of: string; target_date: string; prev_close: number; predicted_open: number;
    gap: { pct: number; pts: number; lo_pts: number; hi_pts: number; lo_open: number; hi_open: number; bucket: string; p_gap_up: number };
    direction: { p_up: number; label: string; confidence: number; expected_cc_pct: number; cc_lo_pct: number; cc_hi_pct: number; p_intraday_up: number; edge_threshold: number; hist_accuracy_at_confidence: number | null };
    range: { pct: number; pts: number; exp_high: number; exp_low: number };
    levels: Record<'R3' | 'R2' | 'R1' | 'P' | 'S1' | 'S2' | 'S3', number>;
    regime: { label: string; note: string };
    plan: { action: string; side: 'LONG' | 'SHORT' | null; confidence: number; reason: string; expected_range_pts: number; entry_zone?: [number, number]; stop?: number; target_1?: number; target_2?: number; risk_reward_t1?: number };
    drivers: Driver[];
    global_snapshot: { key: string; label: string; value: number | null }[];
    vix: { level: number | null; z: number | null };
    model: { trained_through: string; n_train: number };
};
export type Quote = { price: number; prev_close: number; change_pct: number; time: string; source: string };
export type Candle = { time: string; open: number; high: number; low: number; close: number };
export type News = { score: number; label: string; n: number; n_pos: number; n_neg: number; headlines: { title: string; source: string; published: string; link: string; score: number }[] };
export type PostOpen = { open: number; prev_close: number; actual_gap_pct: number; predicted_gap_pct: number; gap_surprise_pct: number; p_intraday_up: number; confidence: number; call: string; expected_range_pts: number; exp_high: number; exp_low: number; note: string };
export type Regs = { model: string; mae_bps: number | null; rmse_bps: number | null; directional_acc: number | null; corr: number | null };
export type Evaluation = {
    report: {
        metrics: {
            n_test_days: number; test_start: string; test_end: string; gap: Regs[]; gap_big_moves: { n: number; model_dir_acc: number; always_up_acc: number; threshold_bps: number }; gap_interval_coverage_80: number; cc_interval_coverage_80: number;
            cc_direction: Record<string, number>; intraday_direction_preopen: Record<string, number>; intraday_direction_postopen: Record<string, number>;
            range: { mae_bps_model: number; mae_bps_atr_baseline: number; corr_model: number };
            calibration_cc: { bin: string; n: number; predicted: number; realised: number }[];
            by_year: { year: number; n: number; gap_dir_acc: number; cc_dir_acc: number }[];
        };
        backtest: Record<string, { total_return: number; sharpe: number; max_drawdown: number; trades: number; win_rate: number | null; avg_trade_bps: number | null }>;
        threshold: number; cost_bps: number;
    };
    equity: { date: string; model_pre_open: number; model_post_open: number; always_long: number }[];
    history: { date: string; pred_gap_pct: number; actual_gap_pct: number; p_up: number; actual_cc_pct: number; pred_range_pct: number; actual_range_pct: number }[];
};
export type TrackRow = { date: string; prev_close: number; pred_open: number; pred_gap_pct: number; p_up: number; actual_open: number | null; actual_close: number | null; gap_correct: boolean | null; direction_correct: boolean | null };

export function useApi<T>(path: string, refreshMs?: number) {
    const [data, setData] = useState<T | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [loading, setLoading] = useState(true);
    const load = useCallback(async () => {
        try {
            const r = await fetch(path);
            if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
            setData(await r.json());
            setError(null);
        } catch (e: any) {
            setError(e.message || 'Request failed');
        } finally {
            setLoading(false);
        }
    }, [path]);
    useEffect(() => {
        load();
        if (!refreshMs) return;
        const t = setInterval(load, refreshMs);
        return () => clearInterval(t);
    }, [load, refreshMs]);
    return { data, error, loading, reload: load };
}

export const fmt = {
    pts: (n: number, d = 0) => n.toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d }),
    pct: (n: number, d = 2, sign = true) => `${sign && n > 0 ? '+' : ''}${(n * 100).toFixed(d)}%`,
    signed: (n: number, d = 0) => `${n > 0 ? '+' : ''}${n.toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d })}`,
    date: (s: string) => new Date(s).toLocaleDateString('en-IN', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' }),
};
export const tone = (n: number) => (n > 0 ? 'text-up' : n < 0 ? 'text-down' : 'text-mute');
