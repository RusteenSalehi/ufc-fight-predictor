/* eslint-disable */
/**
 * GENERATED FILE, do not edit.
 * Source: web/schema/artifacts.schema.json, exported from ufc.publish.schemas.
 * Regenerate with `npm run types:gen` (from web/).
 */

/**
 * The JSON files the site reads, generated from ufc.publish.schemas (schema_version 2). Do not edit; run `uv run python -m ufc.publish schema`.
 */
export interface PublicArtifacts {
  bout: BoutArtifact
  performance: Performance
  upcoming: Upcoming
}
export interface BoutArtifact {
  attribution: string
  bout_id: string
  event: EventInfo
  fighter_a: Fighter
  fighter_b: Fighter
  generated_at: string
  kind: 'bout'
  limited_data: LimitedData
  market: Market
  order: number
  prediction: Prediction
  recent_bouts: RecentBouts
  schema_version: 2
  segment: string | null
  stats: Stats
  title_bout: boolean
  top_factors: TopFactors | null
  weight_class: string
  why: Why | null
}
export interface EventInfo {
  date: string
  event_key: string
  name: string
  wikipedia_page: string
  wikipedia_revision: number | null
}
export interface Fighter {
  name: string
  provisional: boolean
  ref: string | null
  resolution: string
  wikipedia_page: string | null
}
export interface LimitedData {
  limited: boolean
  reasons: string[]
  stale_stats: boolean
}
/**
 * The market's view of the bout from the latest odds snapshot taken
 * before it (M12, D72). Only derived values are published: the vig-free
 * probabilities, their margin-free moneyline and the model's gap to them.
 * The raw American prices stay null (``docs/ODDS_SOURCES.md`` section 3).
 */
export interface Market {
  bookmaker: string | null
  captured_at: string | null
  fighter_a_american: null
  fighter_b_american: null
  model_minus_market_fighter_a: number | null
  model_minus_market_fighter_b: number | null
  no_vig_moneyline: Moneyline | null
  p_fighter_a_no_vig: number | null
  p_fighter_b_no_vig: number | null
  source: string | null
  unavailable: string | null
}
export interface Moneyline {
  fighter_a: number
  fighter_b: number
}
export interface Prediction {
  fair_moneyline: Moneyline
  fair_moneyline_note: string
  model_version: string
  p_fighter_a: number
  p_fighter_b: number
  predicted_at: string
  predicted_winner: ('fighter_a' | 'fighter_b') | null
  prediction_id: number
}
export interface RecentBouts {
  /**
   * @maxItems 5
   */
  fighter_a: PastBout[]
  /**
   * @maxItems 5
   */
  fighter_b: PastBout[]
  note: string
  performance_model: {
    [k: string]: string | number | null
  }
}
export interface PastBout {
  date: string
  deserved_win_probability: number | null
  end_round: number | null
  end_time: string | null
  event: string
  method: string | null
  opponent: string
  opponent_id: string
  result: 'win' | 'loss' | 'draw' | 'nc'
  title_bout: boolean
  weight_class: string | null
}
export interface Stats {
  attribute_sources: {
    fighter_a?: {
      [k: string]: string | null
    }
    fighter_b?: {
      [k: string]: string | null
    }
  }
  note: string
  rows: StatRow[]
  shrink_minutes: number | null
  stance: {
    fighter_a?: string | null
    fighter_b?: string | null
  }
}
export interface StatRow {
  fighter_a: number | null
  fighter_b: number | null
  group: string
  key: string
  kind: string
  label: string
  shrunk: boolean
}
export interface TopFactors {
  fighter_a: Reason[]
  fighter_b: Reason[]
  method: string
}
export interface Reason {
  component: string | null
  detail: string
  inputs: string[]
  log_odds: number
  reason: string
  title: string
  toward: 'fighter_a' | 'fighter_b'
}
export interface Why {
  against: Reason | null
  favored: ('fighter_a' | 'fighter_b') | null
  favored_name: string | null
  /**
   * @maxItems 3
   */
  for: Reason[]
  method: string
  summary: string
}
export interface Performance {
  backtest: Backtest | null
  backtest_unavailable: string | null
  era_shift_caveat: EraShift | null
  generated_at: string
  kind: 'performance'
  live: LiveRecord
  model: ModelInfo
  model_vs_market: ModelVsMarket | null
  schema_version: 2
  separation: string
}
export interface Backtest {
  candidate_version: string
  commands: string[]
  label: string
  production_note: string
  production_version: string
  reports: string
  test_period: HeldOutPeriod
  walk_forward: WalkForward
}
export interface HeldOutPeriod {
  already_seen: boolean
  already_seen_note: string | null
  calibration: CalibrationRow[]
  calibration_buckets: string
  candidate_version: string
  first_date: string
  last_date: string
  metrics: {
    [k: string]: Metrics
  }
  n_no_result: number
  n_scored: number
}
export interface CalibrationRow {
  favorite_win_rate: number | null
  high: number
  log_loss: number | null
  low: number
  mean_confidence: number | null
  n: number
  win_rate_high: number | null
  win_rate_low: number | null
}
export interface Metrics {
  accuracy: number
  brier: number
  ece: number | null
  log_loss: number
  log_loss_high: number | null
  log_loss_low: number | null
  n: number
}
export interface WalkForward {
  folds: Fold[]
  pooled_before_test_period: Pooled
  pooled_test_period: Pooled | null
  schedule: string
}
export interface Fold {
  in_test_period: boolean
  metrics: {
    [k: string]: Metrics
  }
  n_scored: number
  year: number
}
export interface Pooled {
  metrics: {
    [k: string]: Metrics
  }
  /**
   * @minItems 2
   * @maxItems 2
   */
  years: [number, number]
}
export interface EraShift {
  backtest_log_loss: number
  /**
   * @minItems 2
   * @maxItems 2
   */
  backtest_year_range: [number, number]
  /**
   * @minItems 2
   * @maxItems 2
   */
  backtest_years: [number, number]
  test_period_log_loss: number
  text: string
}
export interface LiveRecord {
  bouts: LiveBout[]
  by_model_version: {
    [k: string]: Metrics
  }
  calibration: CalibrationRow[]
  calibration_buckets: string
  counts: {
    scored?: number
    no_result?: number
    pending?: number
    cancelled?: number
    no_live_prediction?: number
    not_found?: number
    unlinked?: number
    disputed?: number
  }
  label: string
  metrics: Metrics | null
  metrics_without_limited_data: Metrics | null
  result_sources: {
    upstream?: number
    wikipedia?: number
  }
  rules: string[]
}
export interface LiveBout {
  bout_id: string
  brier: number | null
  correct: number | null
  detail: string | null
  event_date: string
  event_key: string
  event_name: string
  fighter_a: string
  fighter_b: string
  limited_data: boolean | null
  log_loss: number | null
  model_version: string | null
  outcome: ('fighter_a' | 'fighter_b' | 'draw' | 'nc') | null
  p_fighter_a: number | null
  predicted_at: string | null
  prediction_id: number | null
  result_bout_id: string | null
  result_source: ('upstream' | 'wikipedia') | null
  status:
    | 'scored'
    | 'no_result'
    | 'pending'
    | 'cancelled'
    | 'no_live_prediction'
    | 'not_found'
    | 'unlinked'
    | 'disputed'
}
export interface ModelInfo {
  parent: string | null
  status: string
  version: string
}
/**
 * The pre-registered betting simulation on live predictions (D62, D72).
 */
export interface ModelVsMarket {
  average_overround: number | null
  bouts: MarketBout[]
  clv: Clv
  disclaimer: string
  excluded: ExcludedBout[]
  exclusions: {
    unmatched?: number
    ambiguous?: number
    no_snapshot_before_start?: number
    stale_snapshot?: number
    no_pinnacle_price?: number
  }
  label: string
  metrics: {
    model?: Metrics | null
    market?: Metrics | null
  }
  reference_book: string
  rules: string[]
  sample: MarketSample
  source: string
  strategies: Strategy[]
  unavailable: string | null
}
export interface MarketBout {
  bets: {
    market_favourite?: Bet | null
    model_pick?: Bet | null
    model_edge?: Bet | null
  }
  bout_id: string
  closing_snapshot_at: string
  event_date: string
  event_name: string
  fighter_a: string
  fighter_b: string
  outcome: 'fighter_a' | 'fighter_b' | 'draw' | 'nc'
  p_market_fighter_a: number
  p_model_fighter_a: number
  running_profit: {
    market_favourite?: number
    model_pick?: number
    model_edge?: number
  }
}
export interface Bet {
  profit: number
  side: 'fighter_a' | 'fighter_b'
}
/**
 * Closing line value of the model's live bets (D76).
 */
export interface Clv {
  bouts: ClvBout[]
  exclusions: {
    no_closing_price?: number
    no_bet_time_snapshot?: number
    no_bet_time_price?: number
  }
  explanation: string
  rule: string
  sample: ClvSample
  strategies: ClvStrategy[]
}
export interface ClvBout {
  bet_time_snapshot_at: string
  bets: {
    model_pick?: ClvBet | null
    model_edge?: ClvBet | null
  }
  bout_id: string
  closing_snapshot_at: string
  event_date: string
  event_name: string
  fighter_a: string
  fighter_b: string
  p_bet_time_fighter_a: number
  p_closing_fighter_a: number
  p_model_fighter_a: number
}
export interface ClvBet {
  clv: number
  side: 'fighter_a' | 'fighter_b'
}
export interface ClvSample {
  bouts: number
  settled_live_bouts: number
}
export interface ClvStrategy {
  bets: number
  key: 'model_pick' | 'model_edge'
  mean_clv: number | null
  mean_clv_high: number | null
  mean_clv_low: number | null
  name: string
  no_bet: number
  positive_share: number | null
}
export interface ExcludedBout {
  bout_id: string
  detail: string
  event_date: string
  event_name: string
  fighter_a: string
  fighter_b: string
  reason:
    'unmatched' | 'ambiguous' | 'no_snapshot_before_start' | 'stale_snapshot' | 'no_pinnacle_price'
}
export interface MarketSample {
  bouts: number
  refunded: number
  scored: number
  settled_live_bouts: number
}
export interface Strategy {
  bets: number
  hit_rate: number | null
  key: 'market_favourite' | 'model_pick' | 'model_edge'
  losses: number
  name: string
  no_bet: number
  profit: number
  refunds: number
  roi: number | null
  roi_high: number | null
  roi_low: number | null
  rule: string
  staked: number
  wins: number
}
export interface Upcoming {
  attribution: string
  dataset: Dataset
  /**
   * @minItems 1
   */
  events: [UpcomingEvent, ...UpcomingEvent[]]
  generated_at: string
  kind: 'upcoming'
  model: ModelInfo
  schema_version: 2
  staleness: Staleness
}
export interface Dataset {
  last_event: string | null
  source_commit: string | null
}
export interface UpcomingEvent {
  bouts: UpcomingBout[]
  card_checked_at: string | null
  date: string
  event_key: string
  name: string
  unresolved_bouts: UnpredictedBout[]
  wikipedia_page: string
  wikipedia_revision: number | null
}
export interface UpcomingBout {
  bout_id: string
  detail: string
  fighter_a: FighterBrief
  fighter_b: FighterBrief
  limited_data: boolean
  limited_data_reasons: string[]
  model_version: string
  order: number
  p_fighter_a: number
  p_fighter_b: number
  predicted_at: string
  predicted_winner: ('fighter_a' | 'fighter_b') | null
  segment: string | null
  stale_stats: boolean
  status: 'predicted'
  title_bout: boolean
  weight_class: string
}
export interface FighterBrief {
  name: string
  provisional: boolean
  ref: string | null
  wikipedia_page: string | null
}
export interface UnpredictedBout {
  bout_id: string
  fighter_a: FighterBrief
  fighter_b: FighterBrief
  order: number
  reason: string
  segment: string | null
  status: 'unresolved' | 'not_predicted'
  title_bout: boolean
  weight_class: string
}
export interface Staleness {
  dataset_last_event: string | null
  missing_events: MissingEvent[]
  status: 'current' | 'behind' | 'unknown'
}
export interface MissingEvent {
  bouts: number | null
  date: string
  name: string
  page: string
  read: boolean
}
