use std::io::Write;
use std::path::Path;

use graphirm_graph::GraphStore;

use crate::KnowledgeAction;
use crate::error::GraphirmError;

pub fn run(action: KnowledgeAction, db_path: &Path) -> Result<(), GraphirmError> {
    let store = super::open_store(db_path)?;
    answer(
        action,
        &store,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    )
}

/// Runs `action` on `store`: the answer goes to `out`, remarks about it to `err`.
pub(super) fn answer(
    action: KnowledgeAction,
    store: &GraphStore,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), GraphirmError> {
    match action {
        KnowledgeAction::List { limit, json } => {
            let nodes = store.list_pinned_knowledge(limit)?;
            if nodes.is_empty() && !json {
                writeln!(out, "No pinned knowledge nodes.")?;
            } else {
                print_nodes(&nodes, json, out)?;
            }
            let left_out = store.count_pinned_knowledge()?.saturating_sub(nodes.len());
            if left_out > 0 {
                writeln!(
                    err,
                    "{left_out} newer node(s) not shown; raise --limit to see them"
                )?;
            }
        }
        KnowledgeAction::About {
            names,
            entity_type,
            limit,
            json,
        } => {
            // One more than asked for shows whether the limit left any out.
            let mut nodes = store.pinned_knowledge_about(
                &names,
                entity_type.as_deref(),
                limit.saturating_add(1),
            )?;
            let more = nodes.len() > limit;
            nodes.truncate(limit);
            if nodes.is_empty() && !json {
                writeln!(out, "No pinned knowledge nodes about {}.", names.join(", "))?;
            } else {
                print_nodes(&nodes, json, out)?;
            }
            if more {
                writeln!(err, "older node(s) not shown; raise --limit to see them")?;
            }
        }
        KnowledgeAction::Pin {
            entity,
            summary,
            entity_type,
        } => {
            let mut metadata = serde_json::Map::new();
            metadata.insert("pinned".to_string(), serde_json::json!(true));
            let node = graphirm_graph::GraphNode::new(graphirm_graph::NodeType::Knowledge(
                graphirm_graph::KnowledgeData {
                    entity: entity.clone(),
                    entity_type,
                    summary,
                    confidence: 1.0,
                },
            ));
            let node = graphirm_graph::GraphNode {
                metadata: serde_json::Value::Object(metadata),
                ..node
            };
            let id = store.add_node(node)?;
            writeln!(out, "Pinned: {} ({})", entity, id.0)?;
        }
        KnowledgeAction::Unpin { id } => {
            let node_id = graphirm_graph::NodeId(id);
            let mut node = store.get_node(&node_id)?;
            if let Some(obj) = node.metadata.as_object_mut() {
                obj.remove("pinned");
            }
            store.update_node(&node_id, node)?;
            writeln!(out, "Unpinned: {}", node_id.0)?;
        }
    }
    Ok(())
}

fn print_nodes(
    nodes: &[graphirm_graph::GraphNode],
    json: bool,
    out: &mut dyn Write,
) -> Result<(), GraphirmError> {
    let known = nodes.iter().filter_map(|node| match &node.node_type {
        graphirm_graph::NodeType::Knowledge(kd) => Some((&node.id.0, kd)),
        _ => None,
    });
    if json {
        let notes: Vec<serde_json::Value> = known
            .map(|(id, kd)| {
                serde_json::json!({
                    "id": id,
                    "entity": kd.entity,
                    "entity_type": kd.entity_type,
                    "summary": kd.summary,
                    "confidence": kd.confidence,
                })
            })
            .collect();
        writeln!(out, "{}", serde_json::to_string_pretty(&notes)?)?;
    } else {
        for (id, kd) in known {
            writeln!(
                out,
                "{}  [{}] {}: {}",
                id, kd.entity_type, kd.entity, kd.summary
            )?;
        }
        writeln!(out, "\n{} pinned node(s)", nodes.len())?;
    }
    Ok(())
}
