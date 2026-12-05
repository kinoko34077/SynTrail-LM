/// Prediction Edges — self-supervised next-unit prediction.
///
/// v0.3: Contextual Avoidance — negative feedback accumulates in `avoidance`,
/// keeping positive and negative signals separate.
/// Route Score = Likelihood + Positive Value − Avoidance.
///
/// Phase 5: secondary source_index for O(K) fan-out.
/// Phase 9: last_used_tick + lazy decay.
/// Phase 15: flat arena storage — edges: Vec<PredictionEdge> + edge_index for
///           O(1) point lookup, source_index stores Vec<usize> (arena indices)
///           instead of Vec<UnitId> for direct array access in predict().
use std::collections::HashMap;
use crate::units::UnitId;
use crate::chunks::STRENGTH_DECAY;

pub const PREDICTION_REWARD: f64 = 1.0;

/// A single directed prediction edge: context → next_unit.
///
/// Phase 9: last_used_tick enables lazy decay.
/// Phase C (spec §15): external_route_evidence and usage_strength (practice_confidence) are separate.
///   - external_route_evidence: updated ONLY by Experience (expose_external).
///     Represents "how often this transition was observed in the real world."
///   - usage_strength (practice_confidence): updated by both Experience AND Replay.
///     Represents "how well-practiced this route is."
#[derive(Debug, Clone)]
pub struct PredictionEdge {
    pub context: UnitId,
    pub next_unit: UnitId,
    pub use_count: u32,
    /// Practice confidence — updated by both Experience and Replay.
    pub usage_strength: f64,
    /// External Route Evidence — updated ONLY by Experience (expose_external).
    /// Never modified by Replay. Represents real-world observation frequency.
    pub external_route_evidence: f64,
    pub last_used_tick: u64,
    pub feedback_value: f64,
    pub feedback_count: u32,
    pub avoidance: f64,
}

impl PredictionEdge {
    pub fn new(context: UnitId, next_unit: UnitId) -> Self {
        Self {
            context,
            next_unit,
            use_count: 0,
            usage_strength: 0.0,
            external_route_evidence: 0.0,
            last_used_tick: 0,
            feedback_value: 0.0,
            feedback_count: 0,
            avoidance: 0.0,
        }
    }

    /// Phase 9 Lazy Decay: s_now = s_stored · λ^Δt + reward
    pub fn record_usage_at(&mut self, tick: u64) {
        let elapsed = tick.saturating_sub(self.last_used_tick);
        let decayed = if elapsed > 0 {
            self.usage_strength * STRENGTH_DECAY.powi(elapsed.min(u32::MAX as u64) as i32)
        } else {
            self.usage_strength
        };
        self.usage_strength = decayed + PREDICTION_REWARD;
        self.use_count += 1;
        self.last_used_tick = tick;
    }

    pub fn lazy_strength(&self, current_tick: u64) -> f64 {
        let elapsed = current_tick.saturating_sub(self.last_used_tick);
        if elapsed == 0 {
            self.usage_strength
        } else {
            self.usage_strength * STRENGTH_DECAY.powi(elapsed.min(u32::MAX as u64) as i32)
        }
    }

    #[inline]
    pub fn record_usage(&mut self) {
        self.usage_strength = STRENGTH_DECAY * self.usage_strength + PREDICTION_REWARD;
        self.use_count += 1;
        self.last_used_tick += 1;
    }

    pub fn apply_feedback(&mut self, r: f64, decay: f64) {
        if r >= 0.0 {
            self.feedback_value = decay * self.feedback_value + r;
        } else {
            self.avoidance = decay * self.avoidance + (-r);
        }
        self.feedback_count += 1;
    }

    pub fn confidence(&self) -> f64 {
        if self.use_count > 0 { 1.0 } else { 0.0 }
    }

    pub fn score(&self) -> f64 {
        let practice = (self.usage_strength / 100.0).min(1.0);
        // §8: external evidence distinguishes real-world observation from Replay practice.
        let external = (self.external_route_evidence / 100.0).min(1.0);
        let positive = (self.feedback_value / 10.0).min(1.0);
        let avoid_norm = (self.avoidance / 10.0).min(1.0);
        self.confidence() + practice + external + positive - avoid_norm
    }

    /// §9: Decomposed score for debugging — "why did this route win?"
    /// `cycle_penalty` and `prompt_support` are filled in by the caller when applicable.
    pub fn score_breakdown(&self) -> RouteScoreBreakdown {
        let practice = (self.usage_strength / 100.0).min(1.0);
        let external = (self.external_route_evidence / 100.0).min(1.0);
        let positive = (self.feedback_value / 10.0).min(1.0);
        let avoidance = (self.avoidance / 10.0).min(1.0);
        let total = self.confidence() + practice + external + positive - avoidance;
        RouteScoreBreakdown { practice, external, positive, avoidance, prompt_support: 0.0, cycle_penalty: 0.0, total }
    }
}

/// §9: Decomposed route score for inspection and test verification.
/// `cycle_penalty` and `prompt_support` are set by the generation caller; all other
/// fields are computed directly from the edge at the time score_breakdown() is called.
#[derive(Debug, Clone, Default)]
pub struct RouteScoreBreakdown {
    /// Practice confidence contribution (usage_strength normalized).
    pub practice: f64,
    /// External route evidence contribution (external_route_evidence normalized).
    pub external: f64,
    /// Positive feedback contribution.
    pub positive: f64,
    /// Avoidance penalty (subtracted).
    pub avoidance: f64,
    /// Prompt-context support (filled by Dialogue-mode scorer when implemented).
    pub prompt_support: f64,
    /// Cycle penalty applied by the generation loop (filled by caller).
    pub cycle_penalty: f64,
    /// Final score = confidence + practice + positive − avoidance − cycle_penalty + prompt_support.
    pub total: f64,
}

/// Stores all prediction edges.
///
/// Phase 15 (Flat Arena): edges are stored in a contiguous Vec<PredictionEdge>.
/// `edge_index` maps (context, next_unit) → Vec index for O(1) point lookup.
/// `source_index` maps context → Vec<usize> (arena indices) so that `predict()`
/// walks the flat edge array directly without secondary HashMap lookups.
#[derive(Debug, Default)]
pub struct PredictionStore {
    /// Flat arena — all edges contiguous for cache locality.
    edges: Vec<PredictionEdge>,
    /// (context, next_unit) → index into `edges`.
    edge_index: HashMap<(UnitId, UnitId), usize>,
    /// context → list of arena indices of known successor edges (Phase 5/15).
    source_index: HashMap<UnitId, Vec<usize>>,
}

impl PredictionStore {
    pub fn new() -> Self {
        Self::default()
    }

    // ── Internal helpers ─────────────────────────────────────────────────

    /// Insert a new edge and update both indices.  Caller must verify the
    /// edge does not already exist.
    fn insert_new(&mut self, context: UnitId, next_unit: UnitId) -> usize {
        let idx = self.edges.len();
        self.edges.push(PredictionEdge::new(context, next_unit));
        self.edge_index.insert((context, next_unit), idx);
        self.source_index.entry(context).or_default().push(idx);
        idx
    }

    // ── Public API ────────────────────────────────────────────────────────

    /// Record an edge usage from Replay (practice only): updates usage_strength.
    /// Does NOT update external_route_evidence.
    pub fn observe_at(&mut self, context: UnitId, next_unit: UnitId, tick: u64) {
        let idx = if let Some(&i) = self.edge_index.get(&(context, next_unit)) {
            i
        } else {
            self.insert_new(context, next_unit)
        };
        self.edges[idx].record_usage_at(tick);
    }

    pub fn observe(&mut self, context: UnitId, next_unit: UnitId) {
        self.observe_at(context, next_unit, 0);
    }

    /// Record an edge from an external Experience: updates BOTH usage_strength
    /// AND external_route_evidence. Only call from expose_external paths.
    pub fn observe_external_at(&mut self, context: UnitId, next_unit: UnitId, tick: u64) {
        let idx = if let Some(&i) = self.edge_index.get(&(context, next_unit)) {
            i
        } else {
            self.insert_new(context, next_unit)
        };
        self.edges[idx].record_usage_at(tick);
        self.edges[idx].external_route_evidence += 1.0;
    }

    /// Update practice_confidence only (Replay path). Does not touch external_route_evidence.
    pub fn learn_sequence_at(&mut self, units: &[UnitId], tick: u64) {
        for window in units.windows(2) {
            self.observe_at(window[0], window[1], tick);
        }
    }

    pub fn learn_sequence(&mut self, units: &[UnitId]) {
        self.learn_sequence_at(units, 0);
    }

    /// Update both practice_confidence AND external_route_evidence (Experience path).
    pub fn learn_sequence_external_at(&mut self, units: &[UnitId], tick: u64) {
        for window in units.windows(2) {
            self.observe_external_at(window[0], window[1], tick);
        }
    }

    /// Return candidates for the next unit given `context`, ranked by score.
    ///
    /// Phase 5/15: O(K) via source_index; each entry is a direct arena index.
    pub fn predict(&self, context: UnitId) -> Vec<(&PredictionEdge, f64)> {
        let Some(indices) = self.source_index.get(&context) else {
            return Vec::new();
        };
        let mut candidates: Vec<(&PredictionEdge, f64)> = indices
            .iter()
            .map(|&i| &self.edges[i])
            .map(|edge| (edge, edge.score()))
            .collect();
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates
    }

    pub fn top1(&self, context: UnitId) -> Option<UnitId> {
        self.top1_with_score(context).map(|(unit, _)| unit)
    }

    /// Select just the highest-scoring route without allocating or ranking all candidates.
    pub fn top1_with_score(&self, context: UnitId) -> Option<(UnitId, f64)> {
        let mut best: Option<(UnitId, f64)> = None;
        for &index in self.source_index.get(&context)? {
            let edge = &self.edges[index];
            let score = edge.score();
            if score.is_nan() {
                // Keep the previous stable-sort behavior for unordered scores.
                return self.predict(context).into_iter().next().map(|(e, s)| (e.next_unit, s));
            }
            // Equal scores retain the first inserted edge, as in stable predict().
            if best.is_none_or(|(_, current)| score > current) {
                best = Some((edge.next_unit, score));
            }
        }
        best
    }

    /// Return up to `k` best candidates for `context`, ranked by score.
    pub fn top_k_with_score(&self, context: UnitId, k: usize) -> Vec<(UnitId, f64)> {
        let mut results = self.predict(context);
        results.truncate(k);
        results.into_iter().map(|(e, s)| (e.next_unit, s)).collect()
    }

    pub fn apply_feedback_to_edge(
        &mut self,
        context: UnitId,
        next_unit: UnitId,
        r: f64,
        decay: f64,
    ) {
        if let Some(&idx) = self.edge_index.get(&(context, next_unit)) {
            self.edges[idx].apply_feedback(r, decay);
        }
    }

    /// Return the lazily-decayed strength of a specific edge at `tick`.
    pub fn edge_lazy_strength(&self, context: UnitId, next_unit: UnitId, tick: u64) -> Option<f64> {
        self.edge_index.get(&(context, next_unit))
            .map(|&i| self.edges[i].lazy_strength(tick))
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// §33: Deterministic hash over edge use-counts and weights.
    /// Catches value changes that the count-only fingerprint misses.
    pub fn edge_value_hash(&self) -> u64 {
        // Fold (context, next, use_count, usage_strength bits) in index order.
        // Index order is insertion order — stable within one model lifetime.
        let mut h: u64 = 0x9e3779b97f4a7c15; // Fibonacci hashing seed
        for e in &self.edges {
            h = h.wrapping_mul(6364136223846793005).wrapping_add(e.context.raw() as u64);
            h = h.wrapping_mul(6364136223846793005).wrapping_add(e.next_unit.raw() as u64);
            h = h.wrapping_mul(6364136223846793005).wrapping_add(e.use_count as u64);
            h = h.wrapping_mul(6364136223846793005)
                 .wrapping_add(e.usage_strength.to_bits());
            h = h.wrapping_mul(6364136223846793005)
                 .wrapping_add(e.feedback_value.to_bits());
        }
        h
    }

    /// Iterate all edges for serialisation.
    pub fn iter_all(&self) -> impl Iterator<Item = &PredictionEdge> {
        self.edges.iter()
    }

    /// Get or create an edge for mutation during deserialisation.
    pub fn get_or_create(&mut self, context: UnitId, next_unit: UnitId) -> &mut PredictionEdge {
        let idx = if let Some(&i) = self.edge_index.get(&(context, next_unit)) {
            i
        } else {
            self.insert_new(context, next_unit)
        };
        &mut self.edges[idx]
    }

    /// Read-only point lookup — used by unit tests.
    pub(crate) fn edge_for(&self, context: UnitId, next_unit: UnitId) -> Option<&PredictionEdge> {
        self.edge_index.get(&(context, next_unit)).map(|&i| &self.edges[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::UnitId;

    fn p(id: u32) -> UnitId { UnitId::primitive(id) }

    #[test]
    fn test_observe_creates_edge() {
        let mut store = PredictionStore::new();
        store.observe(p(1), p(2));
        assert_eq!(store.edge_count(), 1);
    }

    #[test]
    fn test_predict_returns_candidate() {
        let mut store = PredictionStore::new();
        store.observe(p(1), p(2));
        let preds = store.predict(p(1));
        assert_eq!(preds.len(), 1);
        assert_eq!(preds[0].0.next_unit, p(2));
    }

    #[test]
    fn test_top1() {
        let mut store = PredictionStore::new();
        for _ in 0..10 { store.observe(p(1), p(2)); }
        for _ in 0..3  { store.observe(p(1), p(3)); }
        assert_eq!(store.top1(p(1)), Some(p(2)));
    }

    #[test]
    fn test_top1_with_score() {
        let mut store = PredictionStore::new();
        for _ in 0..10 { store.observe(p(1), p(2)); }
        let (unit, score) = store.top1_with_score(p(1)).unwrap();
        assert_eq!(unit, p(2));
        assert!(score > 0.0);
    }

    #[test]
    fn test_top1_matches_stable_ranking_across_feedback_and_ties() {
        for offset in 0..32u32 {
            let mut store = PredictionStore::new();
            for i in 0..128u32 {
                let unit = p(100 + (i * 17 + offset) % 128);
                for _ in 0..=(i + offset) % 9 {
                    store.observe(p(1), unit);
                }
                store.apply_feedback_to_edge(p(1), unit, ((i % 7) as f64 - 3.0) / 2.0, 0.99);
            }
            for context in [p(1), p(2)] {
                let expected = store.predict(context).first().map(|(e, s)| (e.next_unit, *s));
                assert_eq!(store.top1_with_score(context), expected);
                assert_eq!(store.top1(context), expected.map(|(unit, _)| unit));
            }
        }
        let mut tied = PredictionStore::new();
        tied.observe(p(1), p(9));
        tied.observe(p(1), p(2));
        assert_eq!(tied.top1(p(1)), Some(p(9)));
        tied.observe(p(1), p(2));
        assert_eq!(tied.top1(p(1)), Some(p(2)));
    }

    #[test]
    fn test_top1_preserves_nonfinite_score_ranking() {
        let mut store = PredictionStore::new();
        let context = p(1);
        store.observe(context, p(9));
        store.get_or_create(context, p(2)).avoidance = f64::NEG_INFINITY;
        store.get_or_create(context, p(3)).usage_strength = f64::NEG_INFINITY;
        assert_eq!(store.top1_with_score(context), Some((p(2), f64::INFINITY)));
        let edge = store.get_or_create(context, p(2));
        edge.usage_strength = f64::NEG_INFINITY;
        assert!(edge.score().is_nan());

        let ranked = store.predict(context);
        let (expected, score) = ranked[0];
        let (unit, actual) = store.top1_with_score(context).unwrap();
        assert_eq!(unit, expected.next_unit);
        assert_eq!(actual.to_bits(), score.to_bits());
    }

    #[test]
    fn test_no_prediction_for_unseen_context() {
        let store = PredictionStore::new();
        assert!(store.top1(p(99)).is_none());
    }

    #[test]
    fn test_learn_sequence() {
        let mut store = PredictionStore::new();
        let seq = vec![p(1), p(2), p(3), p(2), p(3)];
        store.learn_sequence(&seq);
        assert!(store.edge_count() >= 3);
        assert_eq!(store.top1(p(2)), Some(p(3)));
    }

    #[test]
    fn test_strength_increases_with_repetition() {
        let mut store = PredictionStore::new();
        store.observe(p(1), p(2));
        let s1 = store.edge_for(p(1), p(2)).unwrap().usage_strength;
        store.observe(p(1), p(2));
        let s2 = store.edge_for(p(1), p(2)).unwrap().usage_strength;
        assert!(s2 > s1);
    }

    #[test]
    fn test_confidence_binary() {
        let mut store = PredictionStore::new();
        store.observe(p(1), p(2));
        let edge = store.edge_for(p(1), p(2)).unwrap();
        assert_eq!(edge.confidence(), 1.0);
        assert_eq!(edge.use_count, 1);
    }

    #[test]
    fn test_ranked_by_strength() {
        let mut store = PredictionStore::new();
        for _ in 0..20 { store.observe(p(1), p(3)); }
        for _ in 0..5  { store.observe(p(1), p(4)); }
        let ranked = store.predict(p(1));
        assert_eq!(ranked[0].0.next_unit, p(3));
    }

    #[test]
    fn test_apply_feedback_to_edge() {
        let mut store = PredictionStore::new();
        store.observe(p(1), p(2));
        store.apply_feedback_to_edge(p(1), p(2), 1.0, 0.99);
        let edge = store.edge_for(p(1), p(2)).unwrap();
        assert!((edge.feedback_value - 1.0).abs() < 1e-9);
        assert_eq!(edge.feedback_count, 1);
    }

    #[test]
    fn test_feedback_affects_score() {
        let mut store = PredictionStore::new();
        store.observe(p(1), p(2));
        store.observe(p(1), p(3));
        for _ in 0..10 { store.apply_feedback_to_edge(p(1), p(2), -1.0, 0.99); }
        let ranked = store.predict(p(1));
        assert_eq!(ranked[0].0.next_unit, p(3), "p(3) should rank higher after p(2) is penalized");
    }
}
