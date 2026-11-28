'use client';
import { fmt, TrackRow, useApi } from '@/lib/api';
import { BackLink, Badge, Card, ErrorBox, HoverCard, Metric, PageHeader, Skeleton } from '@/components/ui';

const pc = (n: number) => `${(n * 100).toFixed(0)}%`;

export default function TrackRecord() {
    const { data: track, error, reload } = useApi<TrackRow[]>('/api/track-record');
    if (error && !track) return <ErrorBox message={error} retry={reload} />;
    const scored = (track ?? []).filter((t) => t.gap_correct != null);
    const gapHits = scored.filter((t) => t.gap_correct).length;
    const dirHits = scored.filter((t) => t.direction_correct).length;
    const openErr = scored.length ? scored.reduce((s, t) => s + Math.abs((t.actual_open ?? 0) - t.pred_open), 0) / scored.length : null;

    return (
        <div>
            <BackLink href="/performance">Back to performance</BackLink>
            <PageHeader eyebrow="Live results" title="Track record"
                sub={<>Every forecast is saved before the session and checked after the close. Unlike the back-test, these are real calls made in advance. <HoverCard k="trackRecord">How is it scored?</HoverCard></>} />

            <Card>
                <div className="grid gap-6 grid-cols-2 lg:grid-cols-4">
                    <Metric label="Forecasts scored" value={scored.length} sub={`${(track ?? []).length - scored.length} pending`} />
                    <Metric label="Gap direction right" value={scored.length ? pc(gapHits / scored.length) : '—'} sub="Back-test: 73%" />
                    <Metric label="Day direction right" value={scored.length ? pc(dirHits / scored.length) : '—'} sub="Back-test: 60%" />
                    <Metric label="Avg open miss" value={openErr != null ? `${fmt.pts(openErr)} pts` : '—'} sub="Predicted vs actual open" />
                </div>
            </Card>

            <Card className="mt-5" title="All forecasts">
                {!track ? <Skeleton className="h-40" /> : !track.length ? (
                    <p className="text-sm text-mute">No forecasts logged yet. Open the briefing before a session to record one.</p>
                ) : (
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm num">
                            <thead className="text-xs text-mute text-left font-sans">
                                <tr><th className="py-2 font-medium">Date</th><th className="font-medium">Predicted open</th><th className="font-medium">Actual open</th><th className="font-medium">Predicted gap</th><th className="font-medium">P(up)</th><th className="font-medium">Close</th><th className="font-medium">Result</th></tr>
                            </thead>
                            <tbody>
                                {track.map((t) => (
                                    <tr key={t.date} className="border-t border-line/70">
                                        <td className="py-2 font-sans">{t.date}</td>
                                        <td>{fmt.pts(t.pred_open)}</td>
                                        <td>{t.actual_open ? fmt.pts(t.actual_open) : '—'}</td>
                                        <td>{fmt.pct(t.pred_gap_pct)}</td>
                                        <td>{pc(t.p_up)}</td>
                                        <td>{t.actual_close ? fmt.pts(t.actual_close) : '—'}</td>
                                        <td className="font-sans">
                                            {t.gap_correct == null ? <Badge>Pending</Badge> : (
                                                <span className="flex gap-1.5">
                                                    <Badge kind={t.gap_correct ? 'up' : 'down'}>Gap {t.gap_correct ? '✓' : '✗'}</Badge>
                                                    <Badge kind={t.direction_correct ? 'up' : 'down'}>Day {t.direction_correct ? '✓' : '✗'}</Badge>
                                                </span>
                                            )}
                                        </td>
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
