//! What a Pi run cost, as far as Pi reported it (P-0024).

use serde_json::{Map, Value, json};

/// Keys on the Pi Agent node, and in the line `graphirm pi-run` prints.
const TURNS: &str = "turns";
const TOTAL_TOKENS: &str = "total_tokens";
const COST_USD: &str = "cost_usd";
const COST_COMPLETE: &str = "cost_complete";

/// Totals over the finished assistant turns of a run, with or without text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunCost {
    pub turns: u32,
    pub total_tokens: u64,
    /// The sum of the prices Pi reported; `None` when it reported none.
    pub usd: Option<f64>,
    /// Something may have been paid for that `usd` leaves out.
    gaps: bool,
}

impl RunCost {
    /// Counts one finished turn with Pi's `usage` for it.
    pub fn add_turn(&mut self, usage: Option<&Value>, stop_reason: Option<&str>) {
        self.turns += 1;
        let tokens = usage
            .and_then(|u| u.get("totalTokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        self.total_tokens += tokens;
        let price = usage
            .and_then(|u| u.pointer("/cost/total"))
            .and_then(Value::as_f64)
            // Pi writes 0 for a model whose price it does not know.
            .filter(|p| *p > 0.0 || (*p == 0.0 && tokens == 0));
        match price {
            Some(p) => self.usd = Some(self.usd.unwrap_or(0.0) + p),
            None => self.gaps = true,
        }
        // The provider may charge for a turn that was cut off, and Pi then reports no usage.
        if matches!(stop_reason, Some("error" | "aborted")) {
            self.gaps = true;
        }
    }

    /// Notes that something may be missing, such as a line that could not be read.
    pub fn add_gap(&mut self) {
        self.gaps = true;
    }

    /// Adds another run, such as an earlier try.
    pub fn add_run(&mut self, other: &RunCost) {
        self.turns += other.turns;
        self.total_tokens += other.total_tokens;
        self.usd = match (self.usd, other.usd) {
            (None, None) => None,
            (a, b) => Some(a.unwrap_or(0.0) + b.unwrap_or(0.0)),
        };
        self.gaps |= other.gaps;
    }

    /// Whether `usd` is everything the run cost.
    pub fn complete(&self) -> bool {
        self.usd.is_some() && !self.gaps
    }

    /// The totals as metadata for the Pi Agent node.
    pub(super) fn to_metadata(&self) -> Map<String, Value> {
        let mut meta = Map::new();
        meta.insert(TURNS.into(), json!(self.turns));
        meta.insert(TOTAL_TOKENS.into(), json!(self.total_tokens));
        meta.insert(COST_USD.into(), json!(self.usd));
        meta.insert(COST_COMPLETE.into(), json!(self.complete()));
        meta
    }

    /// Reads [`Self::to_metadata`] back. Without the keys, as after a crash, nothing is known.
    pub(super) fn from_metadata(meta: &Value) -> Self {
        Self {
            turns: meta[TURNS].as_u64().unwrap_or(0) as u32,
            total_tokens: meta[TOTAL_TOKENS].as_u64().unwrap_or(0),
            usd: meta[COST_USD].as_f64(),
            gaps: !meta[COST_COMPLETE].as_bool().unwrap_or(false),
        }
    }
}
