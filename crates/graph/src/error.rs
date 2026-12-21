use thiserror::Error;

#[derive(Debug, Error)]
pub enum GraphError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("Connection pool error: {0}")]
    Pool(#[from] r2d2::Error),

    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("Node not found: {0}")]
    NodeNotFound(String),

    #[error("Node is not a knowledge node: {0}")]
    NotKnowledgeNode(String),

    #[error("Node is not an interaction node: {0}")]
    NotInteractionNode(String),

    #[error("Node is not a task node: {0}")]
    NotTaskNode(String),

    #[error("Edge not found: {0}")]
    EdgeNotFound(String),

    #[error("Not a graphirm database: {0}")]
    InvalidImport(String),

    #[error("Graph lock poisoned")]
    LockPoisoned,
}
