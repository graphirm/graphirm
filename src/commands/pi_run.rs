//! `graphirm pi-run`: run Pi on a task and record the run, without Graphirm's agent (P-0014), with
//! optional covering tests, test command and retries (P-0015).

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use crate::error::GraphirmError;

/// Runs Pi in `workdir` on the task in `task_file` and prints one JSON line. Returns whether Pi
/// finished (and, with a test command, the tests passed); the caller sets the exit code.
pub async fn run(
    db_path: &Path,
    workdir: &Path,
    task_file: &Path,
    model: Option<String>,
    timeout: Option<u64>,
    checks: graphirm_agent::pi_delegate::Checks,
) -> Result<bool, GraphirmError> {
    let task = std::fs::read_to_string(task_file)?;
    if !workdir.is_dir() {
        return Err(GraphirmError::Config(format!(
            "--workdir {} is not a folder",
            workdir.display()
        )));
    }
    let mut pi = super::load_agent_config().pi.unwrap_or_default();
    if let Some(m) = model.filter(|m| !m.trim().is_empty()) {
        pi.model = m;
    }
    let graph = Arc::new(super::open_store(db_path)?);
    let timeout = timeout.map(Duration::from_secs);
    // Without --targets or --test the output is exactly P-0014's.
    let (line, ok) = if checks.targets.is_empty() && checks.test.is_none() {
        let run =
            graphirm_agent::pi_delegate::run_pi_direct(graph, workdir, pi, &task, timeout).await?;
        (serde_json::to_string(&run), run.ok)
    } else {
        let run =
            graphirm_agent::pi_delegate::run_pi_checked(graph, workdir, pi, &task, timeout, checks)
                .await?;
        (serde_json::to_string(&run), run.run.ok)
    };
    println!(
        "{}",
        line.map_err(|e| GraphirmError::Config(e.to_string()))?
    );
    Ok(ok)
}
