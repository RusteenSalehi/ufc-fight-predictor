import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatEventDate, formatPercent } from "../format";
import type {
  Clv,
  MarketBout,
  Metrics,
  ModelVsMarket as Data,
  Strategy,
} from "../types/artifacts";
import { CHART, tickStyle } from "./chartTheme";
import { MetricsTable } from "./MetricsTable";
import { Callout, EmptyState } from "./StatusViews";

type Key = Strategy["key"];

// The model's own rules carry the accent; the market favorite is the reference, dashed.
const SERIES: { key: Key; color: string; width: number; dash?: string }[] = [
  { key: "model_edge", color: CHART.model, width: 2.5 },
  { key: "model_pick", color: CHART.logistic, width: 2 },
  { key: "market_favourite", color: CHART.elo, width: 2, dash: "5 4" },
];

const EXCLUSION_LABELS: Record<string, string> = {
  unmatched: "not matched to the odds feed",
  ambiguous: "ambiguous match",
  no_snapshot_before_start: "no snapshot before the card started",
  stale_snapshot: "last snapshot more than 24 hours before the start",
  no_pinnacle_price: "no Pinnacle price in the closing snapshot",
};

function money(v: number): string {
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  return `${sign}$${Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
}

function roi(s: Strategy): string {
  if (s.roi === null) return "—";
  return `${s.roi > 0 ? "+" : ""}${(s.roi * 100).toFixed(1)}%`;
}

function interval(s: Strategy): string | null {
  if (s.roi_low === null || s.roi_high === null) return null;
  return `${(s.roi_low * 100).toFixed(0)}% to ${(s.roi_high * 100).toFixed(0)}%`;
}

interface Row {
  n: number;
  bout: MarketBout;
  model_edge: number;
  model_pick: number;
  market_favourite: number;
}

function TooltipBody({
  active,
  payload,
  names,
}: {
  active?: boolean;
  payload?: { payload: Row }[];
  names: Record<Key, string>;
}) {
  const r = payload?.[0]?.payload;
  if (!active || !r) return null;
  return (
    <div className="rounded-md border border-line-strong bg-surface-2 px-3 py-2 text-xs shadow-lg tabular">
      <p className="font-semibold text-ink">
        {r.n}. {r.bout.fighter_a} vs {r.bout.fighter_b}
      </p>
      <p className="mb-1 text-muted">
        {formatEventDate(r.bout.event_date, false)}
      </p>
      {SERIES.map((s) => (
        <p
          key={s.key}
          className="flex items-center justify-between gap-4 text-ink-2"
        >
          <span className="flex items-center gap-1.5">
            <span
              aria-hidden="true"
              className="h-0.5 w-3"
              style={{ background: s.color }}
            />
            {names[s.key]}
          </span>
          <span>{money(r[s.key])}</span>
        </p>
      ))}
    </div>
  );
}

function RunningChart({
  bouts,
  names,
}: {
  bouts: MarketBout[];
  names: Record<Key, string>;
}) {
  const rows: Row[] = bouts.map((b, i) => ({
    n: i + 1,
    bout: b,
    model_edge: b.running_profit.model_edge ?? 0,
    model_pick: b.running_profit.model_pick ?? 0,
    market_favourite: b.running_profit.market_favourite ?? 0,
  }));
  return (
    <figure>
      <div
        className="h-72 w-full sm:h-80"
        role="img"
        aria-label="Running profit by bout for each strategy; the table below lists the same values"
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={rows}
            margin={{ top: 8, right: 12, bottom: 4, left: 4 }}
          >
            <CartesianGrid stroke={CHART.grid} vertical={false} />
            <ReferenceLine y={0} stroke={CHART.axis} />
            <XAxis
              dataKey="n"
              tick={tickStyle}
              stroke={CHART.axis}
              interval="preserveStartEnd"
            />
            <YAxis
              tickFormatter={(v: number) => money(v)}
              tick={tickStyle}
              stroke={CHART.axis}
              width={56}
            />
            <Tooltip
              content={<TooltipBody names={names} />}
              cursor={{ stroke: CHART.axis }}
            />
            <Legend
              verticalAlign="top"
              height={32}
              iconType="plainline"
              itemSorter={(item) =>
                SERIES.findIndex((s) => s.key === item.dataKey)
              }
              formatter={(value: Key) => (
                <span style={{ color: CHART.ink2, fontSize: 12 }}>
                  {names[value] ?? value}
                </span>
              )}
            />
            {SERIES.map((s) => (
              <Line
                key={s.key}
                dataKey={s.key}
                stroke={s.color}
                strokeWidth={s.width}
                strokeDasharray={s.dash}
                dot={
                  rows.length <= 40
                    ? {
                        r: 3,
                        fill: s.color,
                        stroke: CHART.surface,
                        strokeWidth: 2,
                      }
                    : false
                }
                activeDot={{ r: 5, stroke: CHART.surface, strokeWidth: 2 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="mt-1 text-xs text-muted">
        Running profit in dollars after each bout in the sample, flat $100 per
        bet, in date order.
      </figcaption>
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer text-ink-2">Show as a table</summary>
        <div className="overflow-x-auto">
          <table className="mt-2 w-full min-w-[36rem] text-xs tabular">
            <thead className="text-muted">
              <tr>
                <th className="py-1 text-left font-medium">Bout</th>
                <th className="py-1 text-right font-medium">Model</th>
                <th className="py-1 text-right font-medium">Market</th>
                {SERIES.map((s) => (
                  <th key={s.key} className="py-1 text-right font-medium">
                    {names[s.key]}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.bout.bout_id} className="border-t border-line">
                  <td className="py-1">
                    {r.bout.fighter_a} vs {r.bout.fighter_b}
                    <span className="block text-muted">
                      {formatEventDate(r.bout.event_date, false)}
                    </span>
                  </td>
                  <td className="py-1 text-right">
                    {formatPercent(r.bout.p_model_fighter_a)}
                  </td>
                  <td className="py-1 text-right">
                    {formatPercent(r.bout.p_market_fighter_a)}
                  </td>
                  {SERIES.map((s) => (
                    <td key={s.key} className="py-1 text-right">
                      {money(r[s.key])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-1 text-xs text-muted">
            Model and market columns: the first-named fighter’s probability.
          </p>
        </div>
      </details>
    </figure>
  );
}

function StrategyTable({ strategies }: { strategies: Strategy[] }) {
  return (
    <div className="overflow-x-auto rounded-xl border border-line">
      <table className="w-full min-w-[40rem] text-sm tabular">
        <caption className="sr-only">Simulated results by strategy</caption>
        <thead className="bg-surface-2 text-xs tracking-wide text-ink-2 uppercase">
          <tr>
            <th scope="col" className="px-3 py-2 text-left font-semibold">
              Strategy
            </th>
            <th scope="col" className="px-3 py-2 text-right font-semibold">
              Bets
            </th>
            <th scope="col" className="px-3 py-2 text-right font-semibold">
              Won
            </th>
            <th scope="col" className="px-3 py-2 text-right font-semibold">
              Refunded
            </th>
            <th scope="col" className="px-3 py-2 text-right font-semibold">
              Profit
            </th>
            <th scope="col" className="px-3 py-2 text-right font-semibold">
              ROI (95% interval)
            </th>
          </tr>
        </thead>
        <tbody>
          {strategies.map((s) => (
            <tr key={s.key} className="border-t border-line bg-surface">
              <th scope="row" className="px-3 py-2 text-left font-normal">
                <span className="font-semibold">{s.name}</span>
                <span className="block text-xs text-muted">{s.rule}</span>
              </th>
              <td className="px-3 py-2 text-right">{s.bets}</td>
              <td className="px-3 py-2 text-right">
                {s.wins}
                {s.hit_rate !== null && (
                  <span className="block text-xs text-muted">
                    {formatPercent(s.hit_rate)}
                  </span>
                )}
              </td>
              <td className="px-3 py-2 text-right">{s.refunds}</td>
              <td className="px-3 py-2 text-right">{money(s.profit)}</td>
              <td className="px-3 py-2 text-right">
                {roi(s)}
                {interval(s) && (
                  <span className="block text-xs text-muted">
                    {interval(s)}
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const CLV_EXCLUSION_LABELS: Record<string, string> = {
  no_closing_price: "no closing price",
  no_bet_time_snapshot:
    "no snapshot between the prediction and 24 hours before the card",
  no_bet_time_price: "no Pinnacle price in the bet-time snapshot",
};

// CLV is a difference of probabilities, shown in percentage points.
function points(v: number): string {
  return `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(1)} pts`;
}

function ClvSection({ clv }: { clv: Clv }) {
  const excluded = Object.entries(clv.exclusions).filter(([, n]) => n > 0);
  return (
    <div className="space-y-2" data-testid="market-clv">
      <h3 className="text-sm font-semibold text-ink-2">Closing line value</h3>
      <p className="text-sm text-ink-2">{clv.explanation}</p>
      {clv.sample.bouts === 0 ? (
        <p className="text-sm text-muted">
          No live bout has both a bet-time and a closing price yet.
        </p>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-line">
          <table className="w-full min-w-[32rem] text-sm tabular">
            <caption className="sr-only">
              Closing line value by strategy
            </caption>
            <thead className="bg-surface-2 text-xs tracking-wide text-ink-2 uppercase">
              <tr>
                <th scope="col" className="px-3 py-2 text-left font-semibold">
                  Strategy
                </th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">
                  Bets
                </th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">
                  Mean CLV (95% interval)
                </th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">
                  Positive CLV
                </th>
              </tr>
            </thead>
            <tbody>
              {clv.strategies.map((s) => (
                <tr key={s.key} className="border-t border-line bg-surface">
                  <th scope="row" className="px-3 py-2 text-left font-semibold">
                    {s.name}
                  </th>
                  <td className="px-3 py-2 text-right">{s.bets}</td>
                  <td className="px-3 py-2 text-right">
                    {s.mean_clv === null ? "—" : points(s.mean_clv)}
                    {s.mean_clv_low !== null && s.mean_clv_high !== null && (
                      <span className="block text-xs text-muted">
                        {points(s.mean_clv_low)} to {points(s.mean_clv_high)}
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-right">
                    {s.positive_share === null
                      ? "—"
                      : formatPercent(s.positive_share)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="text-xs text-muted">
        {clv.sample.bouts} of {clv.sample.settled_live_bouts} settled live bouts
        have both prices.
        {excluded
          .map(
            ([reason, n]) =>
              ` ${n} excluded: ${CLV_EXCLUSION_LABELS[reason] ?? reason}.`,
          )
          .join("")}{" "}
        {clv.rule}
      </p>
    </div>
  );
}

export function ModelVsMarket({ data }: { data: Data }) {
  const names = Object.fromEntries(
    data.strategies.map((s) => [s.key, s.name]),
  ) as Record<Key, string>;
  const excluded = Object.entries(data.exclusions).filter(([, n]) => n > 0);
  const nExcluded = excluded.reduce((t, [, n]) => t + n, 0);
  const metrics = Object.fromEntries(
    Object.entries(data.metrics).filter(([, m]) => m !== null),
  ) as Record<string, Metrics>;
  return (
    <div className="space-y-5">
      <p className="text-sm text-ink-2">{data.label}.</p>
      <Callout tone="caution" title="A simulation, not betting advice">
        {data.disclaimer}
      </Callout>

      <dl className="grid grid-cols-3 gap-2" data-testid="market-sample">
        {[
          { label: "Bouts in the sample", value: data.sample.bouts },
          { label: "With a winner", value: data.sample.scored },
          { label: "Live bouts excluded", value: nExcluded },
        ].map((t) => (
          <div
            key={t.label}
            className="rounded-lg border border-line bg-surface p-3"
          >
            <dt className="text-xs text-muted">{t.label}</dt>
            <dd className="mt-0.5 font-display text-3xl font-bold tabular">
              {t.value.toLocaleString("en-US")}
            </dd>
          </div>
        ))}
      </dl>

      {data.unavailable !== null ? (
        <EmptyState title="Market comparison not available">
          {data.unavailable}.
        </EmptyState>
      ) : data.sample.bouts === 0 ? (
        <EmptyState title="No live bout with a closing line yet">
          A bout enters this comparison once its live prediction is scored and
          the odds snapshot before its card meets the closing-line rule.
        </EmptyState>
      ) : (
        <div className="space-y-5">
          <StrategyTable strategies={data.strategies} />
          <div className="rounded-xl border border-line bg-surface p-4 sm:p-5">
            <h3 className="font-display text-xl font-semibold tracking-wide uppercase">
              Running totals
            </h3>
            <RunningChart bouts={data.bouts} names={names} />
          </div>
          {Object.keys(metrics).length > 0 && (
            <div>
              <h3 className="mb-2 text-sm font-semibold text-ink-2">
                Probability quality on the same bouts
              </h3>
              <MetricsTable
                metrics={metrics}
                caption="Model and closing market on the same live bouts"
              />
            </div>
          )}
          <ClvSection clv={data.clv} />
          {data.sample.refunded > 0 && (
            <p className="text-xs text-muted">
              {data.sample.refunded} draw{data.sample.refunded === 1 ? "" : "s"}{" "}
              or no contest
              {data.sample.refunded === 1 ? "" : "s"} refunded.
            </p>
          )}
          {data.average_overround !== null && (
            <p className="text-xs text-muted">
              Average margin removed from the closing prices:{" "}
              {formatPercent(data.average_overround, 1)}.
            </p>
          )}
        </div>
      )}

      {excluded.length > 0 && (
        <ul className="text-sm text-ink-2" data-testid="market-exclusions">
          {excluded.map(([reason, n]) => (
            <li key={reason}>
              {n} excluded: {EXCLUSION_LABELS[reason] ?? reason}
            </li>
          ))}
        </ul>
      )}

      <details className="text-xs leading-relaxed text-muted">
        <summary className="cursor-pointer text-ink-2">
          Rules (fixed before any odds results)
        </summary>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          {data.rules.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
        <p className="mt-2">
          Odds: {data.source}, reference book {data.reference_book}. Only
          derived values are published.
        </p>
      </details>
    </div>
  );
}
