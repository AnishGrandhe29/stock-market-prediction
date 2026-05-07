'use client';

import { useEffect, useRef } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
    createChart, ColorType, IChartApi,
    LineStyle, CrosshairMode,
} from 'lightweight-charts';
import { stocksAPI } from '@/lib/api';
import type { PredictionData } from '@/types/dashboard.types';

interface SimplePriceChartProps {
    prediction?: PredictionData;
}

export function SimplePriceChart({ prediction }: SimplePriceChartProps) {
    const containerRef = useRef<HTMLDivElement>(null);
    const chartRef = useRef<IChartApi | null>(null);

    const { data: historyData, isLoading } = useQuery({
        queryKey: ['price-history'],
        queryFn: () => stocksAPI.getHistory('^NSEI', 60),
        staleTime: 5 * 60 * 1000,
    });

    useEffect(() => {
        if (!containerRef.current) return;

        // Destroy previous chart before rebuilding
        if (chartRef.current) {
            chartRef.current.remove();
            chartRef.current = null;
        }

        // Use fallback width of 600 if container hasn't painted yet (width = 0)
        const initialWidth = containerRef.current.clientWidth || 600;

        const chart = createChart(containerRef.current, {
            layout: {
                background: { type: ColorType.Solid, color: 'transparent' },
                textColor: '#918f9a',
            },
            grid: {
                vertLines: { color: 'rgba(70,69,84,0.15)' },
                horzLines: { color: 'rgba(70,69,84,0.15)' },
            },
            width: initialWidth,
            height: 340,
            rightPriceScale: {
                borderVisible: false,
                textColor: '#918f9a',
            },
            timeScale: {
                borderVisible: false,
                timeVisible: true,
                barSpacing: 10,
            },
            crosshair: {
                mode: CrosshairMode.Normal,
                vertLine: {
                    color: 'rgba(192,193,255,0.4)',
                    labelBackgroundColor: '#c0c1ff',
                    style: LineStyle.Dashed,
                    width: 1,
                },
                horzLine: {
                    color: 'rgba(192,193,255,0.4)',
                    labelBackgroundColor: '#c0c1ff',
                    style: LineStyle.Dashed,
                    width: 1,
                },
            },
            handleScale: true,
            handleScroll: true,
        });

        chartRef.current = chart;

        const candleSeries = chart.addCandlestickSeries({
            upColor:        '#4edea3',
            downColor:      '#ffb2b7',
            borderUpColor:  '#4edea3',
            borderDownColor:'#ffb2b7',
            wickUpColor:    '#4edea3',
            wickDownColor:  '#ffb2b7',
        });

        const volumeSeries = chart.addHistogramSeries({
            color: '#6366f1',
            priceFormat: { type: 'volume' },
            priceScaleId: '',
        });
        volumeSeries.priceScale().applyOptions({
            scaleMargins: { top: 0.88, bottom: 0 },
        });

        const rawData = historyData?.data;
        if (Array.isArray(rawData) && rawData.length > 0) {
            const sorted = [...rawData].sort((a: any, b: any) =>
                a.date > b.date ? 1 : -1
            );
            const seen = new Set<string>();
            const prices = sorted.filter((p: any) => {
                if (seen.has(p.date)) return false;
                seen.add(p.date);
                return true;
            });

            const formatTime = (d: any) => {
                if (!d) return '';
                if (typeof d === 'string') return d.split('T')[0];
                return d;
            };

            candleSeries.setData(
                prices.map((p: any) => ({
                    time: formatTime(p.date),
                    open: p.open, high: p.high, low: p.low, close: p.close,
                }))
            );
            volumeSeries.setData(
                prices.map((p: any) => ({
                    time: formatTime(p.date),
                    value: p.volume || 0,
                    color: p.close >= p.open
                        ? 'rgba(78,222,163,0.35)'
                        : 'rgba(255,178,183,0.35)',
                }))
            );

            // AI prediction overlay
            if (prediction?.predicted_open && prediction?.target_date) {
                const predLine = chart.addLineSeries({
                    color: '#c0c1ff',
                    lineWidth: 2,
                    lineStyle: LineStyle.Dashed,
                    crosshairMarkerVisible: true,
                    crosshairMarkerRadius: 5,
                    crosshairMarkerBorderColor: '#c0c1ff',
                    crosshairMarkerBackgroundColor: '#c0c1ff',
                    lastValueVisible: true,
                    priceLineVisible: false,
                    title: 'AI Pred.',
                });
                const lastCandle = prices[prices.length - 1];
                if (lastCandle) {
                    predLine.setData([
                        { time: formatTime(lastCandle.date), value: lastCandle.close },
                        { time: formatTime(prediction.target_date), value: prediction.predicted_open },
                    ]);
                }
            }

            chart.timeScale().fitContent();
        }

        // Resize observer keeps chart width in sync with container
        const ro = new ResizeObserver((entries) => {
            const entry = entries[0];
            if (entry && chartRef.current) {
                chartRef.current.applyOptions({ width: entry.contentRect.width || 600 });
            }
        });
        ro.observe(containerRef.current);

        return () => {
            ro.disconnect();
            if (chartRef.current) {
                chartRef.current.remove();
                chartRef.current = null;
            }
        };
    }, [historyData, prediction]);

    return (
        <div style={{ position: 'relative', height: 340 }}>
            {/* Loading state */}
            {isLoading && (
                <div style={{
                    position: 'absolute', inset: 0,
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    background: 'var(--surface-base)', borderRadius: 8, zIndex: 1,
                }}>
                    <div style={{ textAlign: 'center' }}>
                        <div style={{
                            width: 32, height: 32, borderRadius: '50%',
                            border: '3px solid rgba(192,193,255,0.15)',
                            borderTopColor: 'var(--color-primary)',
                            animation: 'spin 0.8s linear infinite',
                            margin: '0 auto 8px',
                        }} />
                        <p style={{ color: 'var(--text-muted)', fontSize: '0.75rem' }}>
                            Loading NIFTY 50 data...
                        </p>
                    </div>
                </div>
            )}
            {/* Empty state */}
            {!isLoading && (!historyData?.data || (historyData.data as any[]).length === 0) && (
                <div style={{
                    position: 'absolute', inset: 0,
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    background: 'var(--surface-base)', borderRadius: 8, zIndex: 1,
                }}>
                    <div style={{ textAlign: 'center' }}>
                        <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: 4 }}>
                            No historical data available
                        </p>
                        <p style={{ color: 'var(--text-disabled)', fontSize: '0.75rem' }}>
                            Run data population script to load prices
                        </p>
                    </div>
                </div>
            )}
            {/* Chart canvas */}
            <div ref={containerRef} style={{ width: '100%', height: 340 }} />
        </div>
    );
}
