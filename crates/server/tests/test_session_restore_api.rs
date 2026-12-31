#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use chrono::Utc;

    use graphirm_agent::{AgentConfig, SessionStatus};
    use graphirm_graph::{GraphNode, GraphStore, NodeId, NodeType, nodes::AgentData};
    use graphirm_server::{SessionId, build_restored_session_handles, restore_sessions_from_graph};

    #[tokio::test]
    async fn test_restore_sessions_from_graph_empty() {
        // Empty graph should return empty hashmap
        let graph = Arc::new(GraphStore::open_memory().unwrap());
        let sessions: HashMap<String, _> = restore_sessions_from_graph(&graph, None).await.unwrap();
        assert_eq!(sessions.len(), 0);
    }

    #[tokio::test]
    async fn test_restore_sessions_from_graph_with_agents() {
        let graph = Arc::new(GraphStore::open_memory().unwrap());

        // Add agent node representing a completed session
        let agent = GraphNode {
            id: NodeId("session-001".to_string()),
            node_type: NodeType::Agent(AgentData {
                name: "build".to_string(),
                model: "claude-sonnet-4".to_string(),
                status: "completed".to_string(),
                system_prompt: None,
            }),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            metadata: serde_json::json!({}),
        };

        let _agent_id = graph.add_node(agent.clone()).unwrap();

        // Restore sessions
        let sessions: HashMap<String, _> = restore_sessions_from_graph(&graph, None).await.unwrap();

        // Verify session was restored
        assert_eq!(sessions.len(), 1);
        assert!(sessions.contains_key("session-001"));

        let metadata = &sessions["session-001"];
        assert_eq!(metadata.session_id, "session-001");
        assert_eq!(metadata.name, "build");
        assert_eq!(metadata.model, "claude-sonnet-4");
        assert_eq!(metadata.status, SessionStatus::Completed);
    }

    #[tokio::test]
    async fn test_restore_sessions_status_mapping() {
        let graph = Arc::new(GraphStore::open_memory().unwrap());

        // Create sessions with different statuses
        let agent_active = GraphNode {
            id: NodeId("session-active".to_string()),
            node_type: NodeType::Agent(AgentData {
                name: "active".to_string(),
                model: "claude-sonnet-4".to_string(),
                status: "active".to_string(),
                system_prompt: None,
            }),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            metadata: serde_json::json!({}),
        };

        let agent_failed = GraphNode {
            id: NodeId("session-failed".to_string()),
            node_type: NodeType::Agent(AgentData {
                name: "error".to_string(),
                model: "claude-haiku-4".to_string(),
                status: "failed".to_string(),
                system_prompt: None,
            }),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            metadata: serde_json::json!({}),
        };

        graph.add_node(agent_active).unwrap();
        graph.add_node(agent_failed).unwrap();

        let sessions: HashMap<String, _> = restore_sessions_from_graph(&graph, None).await.unwrap();

        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions["session-active"].status, SessionStatus::Idle);
        assert_eq!(sessions["session-failed"].status, SessionStatus::Failed);
    }

    #[tokio::test]
    async fn test_api_list_sessions_includes_restored() {
        // This test verifies that restored sessions are included in the API list
        // The list_sessions handler iterates over the sessions registry and returns them
        let graph = Arc::new(GraphStore::open_memory().unwrap());

        // Add multiple agent nodes representing restored sessions
        let sessions_data = vec![
            (
                "session-api-001",
                "auth-refactor",
                "claude-sonnet-4",
                "completed",
            ),
            (
                "session-api-002",
                "feature-build",
                "claude-haiku-4",
                "active",
            ),
            ("session-api-003", "debug-error", "gpt-4o", "failed"),
        ];

        for (id, name, model, status) in sessions_data {
            let agent = GraphNode {
                id: NodeId(id.to_string()),
                node_type: NodeType::Agent(AgentData {
                    name: name.to_string(),
                    model: model.to_string(),
                    status: status.to_string(),
                    system_prompt: None,
                }),
                created_at: Utc::now(),
                updated_at: Utc::now(),
                metadata: serde_json::json!({}),
            };

            graph.add_node(agent).unwrap();
        }

        // Restore sessions from graph (simulates server startup)
        let sessions = restore_sessions_from_graph(&graph, None).await.unwrap();

        // Verify all sessions were restored with correct data
        assert_eq!(sessions.len(), 3);

        assert_eq!(sessions["session-api-001"].name, "auth-refactor");
        assert_eq!(sessions["session-api-001"].status, SessionStatus::Completed);

        assert_eq!(sessions["session-api-002"].name, "feature-build");
        assert_eq!(sessions["session-api-002"].status, SessionStatus::Idle);

        assert_eq!(sessions["session-api-003"].name, "debug-error");
        assert_eq!(sessions["session-api-003"].status, SessionStatus::Failed);

        // Verify all sessions have required fields populated
        for (session_id, metadata) in &sessions {
            assert_eq!(metadata.session_id, *session_id);
            assert!(!metadata.name.is_empty());
            assert!(!metadata.model.is_empty());
            assert!(!metadata.created_at.to_string().is_empty());
        }
    }

    fn restored_graph_with_one_agent(id: &str) -> Arc<GraphStore> {
        let graph = Arc::new(GraphStore::open_memory().unwrap());
        graph
            .add_node(GraphNode {
                id: NodeId(id.to_string()),
                node_type: NodeType::Agent(AgentData {
                    name: "restored".to_string(),
                    model: "claude-sonnet-4".to_string(),
                    status: "idle".to_string(),
                    system_prompt: None,
                }),
                created_at: Utc::now(),
                updated_at: Utc::now(),
                metadata: serde_json::json!({}),
            })
            .unwrap();
        graph
    }

    /// A session keeps the reply format it was created with when the server
    /// restarts with a different `[agent.reply_pieces]` default; a session with
    /// no recorded flag follows the server.
    #[tokio::test]
    async fn test_restored_session_keeps_its_reply_format() {
        for created_with in [true, false] {
            let graph = Arc::new(GraphStore::open_memory().unwrap());
            let mut created = AgentConfig::default();
            created.set_reply_pieces(created_with);
            let session = graphirm_agent::Session::new(graph.clone(), created).unwrap();

            let mut server = AgentConfig::default();
            server.set_reply_pieces(!created_with);
            let restored = restore_sessions_from_graph(&graph, None).await.unwrap();
            let handles = build_restored_session_handles(&graph, &server, None, restored);
            let handle = &handles[&SessionId::from(session.id.0.as_str())];
            assert_eq!(
                handle.session.agent_config.reply_pieces_enabled(),
                created_with
            );
        }

        let graph = restored_graph_with_one_agent("session-before-flag");
        let mut server = AgentConfig::default();
        server.set_reply_pieces(true);
        let restored = restore_sessions_from_graph(&graph, None).await.unwrap();
        let handles = build_restored_session_handles(&graph, &server, None, restored);
        assert!(
            handles[&SessionId::from("session-before-flag")]
                .session
                .agent_config
                .reply_pieces_enabled()
        );
    }

    /// The model gets the conversation from before the restart, and turn numbers go on (B-0013).
    #[tokio::test]
    async fn test_restored_session_continues_its_conversation() {
        let graph = Arc::new(GraphStore::open_memory().unwrap());
        let config = AgentConfig::default();
        let before = graphirm_agent::Session::new(graph.clone(), config.clone()).unwrap();
        before.add_user_message("before one").await.unwrap();
        before.add_user_message("before two").await.unwrap();

        let restored = restore_sessions_from_graph(&graph, None).await.unwrap();
        let handles = build_restored_session_handles(&graph, &config, None, restored);
        let session = &handles[&SessionId::from(before.id.0.as_str())].session;
        let prompt = session.add_user_message("after").await.unwrap();

        let thread = graph.conversation_thread(&prompt).unwrap();
        let sent: Vec<&str> = thread
            .iter()
            .rev()
            .map(|node| match &node.node_type {
                NodeType::Interaction(message) => message.content.as_str(),
                other => panic!("expected a message, got {other:?}"),
            })
            .collect();
        assert_eq!(sent, ["before one", "before two", "after"]);
        assert_eq!(session.current_turn(), 3);
    }

    /// A restart must not start `max_session_tokens` over (B-0015).
    #[tokio::test]
    async fn test_restored_session_keeps_its_token_count_and_cap() {
        use graphirm_agent::{EventBus, Session, run_agent_loop};
        use graphirm_llm::{MockProvider, MockResponse, stream::TokenUsage};

        async fn answer(session: &Session, llm: &Arc<MockProvider>) {
            session.add_user_message("go").await.unwrap();
            let tools = graphirm_tools::ToolRegistry::new();
            let (events, cancel) = (EventBus::new(), Default::default());
            // The cap ends the run, as a result or as an error: the counts below tell which.
            let _ = run_agent_loop(session, llm.clone(), &tools, &events, &cancel).await;
        }

        let graph = Arc::new(GraphStore::open_memory().unwrap());
        let config = AgentConfig {
            max_session_tokens: Some(100),
            ..AgentConfig::default()
        };
        let reply = |input, output| {
            let usage = TokenUsage::new(input, output);
            MockResponse::text("answer").with_usage(usage)
        };
        let llm = Arc::new(MockProvider::new(vec![
            reply(30, 10),
            reply(40, 20),
            reply(1, 1),
        ]));
        let before = Session::new(graph.clone(), config.clone()).unwrap();
        answer(&before, &llm).await;
        answer(&before, &llm).await;
        assert_eq!(before.llm_tokens_used(), 100);

        let restored = restore_sessions_from_graph(&graph, None).await.unwrap();
        let handles = build_restored_session_handles(&graph, &config, None, restored);
        let after = &handles[&SessionId::from(before.id.0.as_str())].session;
        assert_eq!(after.llm_tokens_used(), 100);
        answer(after, &llm).await;
        assert_eq!(
            llm.call_count(),
            2,
            "the cap was reached before the restart"
        );
    }

    /// Restored sessions must honour `[agent] default_auto_approve` exactly like
    /// freshly created ones, with a gate attached so the toggle endpoint works.
    #[tokio::test]
    async fn test_restored_session_handles_honour_default_auto_approve() {
        for default_auto_approve in [true, false] {
            let graph = restored_graph_with_one_agent("session-restore-aa");
            let restored = restore_sessions_from_graph(&graph, None).await.unwrap();

            let config = AgentConfig {
                default_auto_approve,
                ..AgentConfig::default()
            };
            let handles = build_restored_session_handles(&graph, &config, None, restored);
            assert_eq!(handles.len(), 1);
            let handle = &handles[&SessionId::from("session-restore-aa")];

            assert_eq!(
                handle.hitl.is_auto_approve(),
                default_auto_approve,
                "restored gate flag must equal default_auto_approve={default_auto_approve}"
            );
            assert!(handle.hitl.is_headless());
            let gate = handle
                .session
                .hitl
                .as_ref()
                .expect("restored session must have a HitlGate attached");
            assert!(Arc::ptr_eq(gate, &handle.hitl));
        }
    }
}
