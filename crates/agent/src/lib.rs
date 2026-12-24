pub mod briefing;
pub mod compact;
pub mod config;
pub mod context;
pub mod context_stats;
pub mod coordinator;
pub mod delegate;
pub mod error;
pub mod escalation;
pub mod event;
pub mod event_sink;
mod graph_query_guard;
pub mod hitl;
pub mod hitl_judge;
pub mod impact;
pub mod import;
pub mod knowledge;
pub mod multi;
pub mod pi_delegate;
pub mod reply_judge;
pub mod router;
pub mod session;
pub mod strategy;
mod tool_gate;
pub mod trace_analysis;
pub mod trace_analysis_tool;
pub mod workflow;
pub mod workspace;

pub use compact::{
    CompactionConfig, CompactionResult, compact_context, compaction_status, is_compacted,
    resolve_compaction_model,
};
pub use config::{AgentConfig, AgentMode, Permission};
pub use context::{
    ContextConfig, ContextWindow, EdgeWeights, ScoredNode, build_context, build_context_with_stats,
    build_subagent_context, estimate_tokens, estimate_tokens_str, fit_to_budget, score_node,
    score_recency, warm_token_counter,
};
pub use context_stats::ContextStats;
pub use coordinator::Coordinator;
pub use delegate::SubagentTool;
pub use error::AgentError;
pub use event::{AgentEvent, EventBus};
pub use event_sink::EventBusSink;
pub use hitl::{HitlDecision, HitlGate, JudgeOutcome, PendingApproval, is_destructive_tool};
pub use hitl_judge::{DestructiveJudge, JudgeVerdict, build_judge};
pub use import::{
    cursor::ParsedTranscript, cursor::ParsedTurn, cursor::parse_transcript,
    cursor::write_transcript,
};
pub use multi::{
    AgentRegistry, LlmFactory, SubagentHandle, collect_subagent_results, spawn_subagent,
    wait_for_dependencies, wait_for_subagents,
};
pub use pi_delegate::{PiDelegateTool, apply_pi_delegate_system_notice, register_pi_delegate};
pub use router::{ModelRouter, ModelRoutingConfig, ModelTier, RoutingRule, TurnSignals};
pub use session::{Session, SessionMetadata, SessionStatus, open_session_graph};
pub use strategy::{
    ObjectiveWeights, RoutingDecision, RoutingStrategy, SessionScore, TurnOutcome,
    compute_session_score,
};
pub use trace_analysis_tool::TraceAnalysisTool;
pub use workflow::run_agent_loop;

// Glibc < 2.38 compatibility shim for ort's prebuilt binary.
//
// ort 2.0 ships a prebuilt ONNX Runtime that was compiled against glibc 2.38,
// which introduced C23-compliant `__isoc23_strtoll` / `__isoc23_strtol` /
// `__isoc23_strtoull` symbol names. Ubuntu 22.04 (glibc 2.35) does not have
// them. We provide thin wrappers that forward to the identical old-style
// symbols so the linker is satisfied on older hosts.
//
// Harmless on hosts with glibc >= 2.38 — the forwarding functions add one
// extra indirection before reaching the real libc symbol.
#[cfg(all(target_os = "linux", feature = "local-extraction"))]
mod glibc_compat {
    use std::ffi::{c_char, c_int, c_long};

    unsafe extern "C" {
        fn strtoll(nptr: *const c_char, endptr: *mut *mut c_char, base: c_int) -> i64;
        fn strtoull(nptr: *const c_char, endptr: *mut *mut c_char, base: c_int) -> u64;
        fn strtol(nptr: *const c_char, endptr: *mut *mut c_char, base: c_int) -> c_long;
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn __isoc23_strtoll(
        nptr: *const c_char,
        endptr: *mut *mut c_char,
        base: c_int,
    ) -> i64 {
        unsafe { strtoll(nptr, endptr, base) }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn __isoc23_strtoull(
        nptr: *const c_char,
        endptr: *mut *mut c_char,
        base: c_int,
    ) -> u64 {
        unsafe { strtoull(nptr, endptr, base) }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn __isoc23_strtol(
        nptr: *const c_char,
        endptr: *mut *mut c_char,
        base: c_int,
    ) -> c_long {
        unsafe { strtol(nptr, endptr, base) }
    }
}
