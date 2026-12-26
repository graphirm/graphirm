import * as vscode from 'vscode';

import { graphirmAuthHeaders } from './authHeaders';

export interface Session {
  id: string;
  agent: string;
  model: string;
  status:
    | 'idle'
    | 'running'
    | 'completed'
    | 'failed'
    | 'cancelled'
    | 'token_cap_exceeded';
  created_at: string;
  tokens_used?: number;
  max_session_tokens?: number | null;
  /** The tool call or pause that waits for a human now. Older servers do not report it. */
  pending_approval?: {
    node_id: string;
    tool_name: string;
    arguments: unknown;
    is_pause: boolean;
  };
}

export interface Message {
  id: string;
  role: 'user' | 'assistant' | 'tool';
  content: string;
  created_at: string;
}

// Raw node as returned by the server — node_type is a tagged union object.
interface RawNode {
  id: string;
  node_type: { type: string; role?: string; content?: string; [k: string]: unknown };
  created_at: string;
  updated_at: string;
  metadata: Record<string, unknown>;
}

export interface GraphNode {
  id: string;
  node_type: { type: string; [k: string]: unknown };
  created_at: string;
  metadata: Record<string, unknown>;
}

export interface GraphEdge {
  id: string;
  edge_type: string;
  source: string;
  target: string;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/** A click on an approval card or on the pause button. */
export interface HitlDecision {
  session_id: string;
  action: 'approve' | 'reject' | 'modify' | 'pause' | 'resume';
  /** The waiting tool call. Pause and resume are about the whole session. */
  node_id?: string;
  reason?: string;
  modified_args?: unknown;
}

function serverUrl(): string {
  return vscode.workspace
    .getConfiguration('graphirm')
    .get<string>('serverUrl', 'http://localhost:5555');
}

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${serverUrl()}${path}`;
  const extra = (options?.headers as Record<string, string> | undefined) ?? {};
  const res = await fetch(url, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...graphirmAuthHeaders(),
      ...extra,
    },
  });
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${await res.text()}`);
  }
  if (res.status === 204 || res.headers.get('content-length') === '0') {
    return undefined as T;
  }
  return res.json() as Promise<T>;
}

export const ApiClient = {
  listSessions: () => apiFetch<Session[]>('/api/sessions'),

  createSession: (name: string) =>
    apiFetch<Session>('/api/sessions', {
      method: 'POST',
      body: JSON.stringify({ agent: name }),
    }),

  getSession: (id: string) => apiFetch<Session>(`/api/sessions/${id}`),

  getMessages: async (id: string): Promise<Message[]> => {
    const nodes = await apiFetch<RawNode[]>(`/api/sessions/${id}/messages`);
    return nodes
      .filter(n => n.node_type.type === 'Interaction' && n.node_type.role)
      .map(n => ({
        id: n.id,
        role: n.node_type.role as 'user' | 'assistant' | 'tool',
        content: (n.node_type.content as string) ?? '',
        created_at: n.created_at,
      }));
  },

  sendPrompt: (id: string, content: string) =>
    apiFetch<{ node_id: string }>(`/api/sessions/${id}/prompt`, {
      method: 'POST',
      body: JSON.stringify({ content }),
    }),

  abortSession: (id: string) =>
    apiFetch<void>(`/api/sessions/${id}/abort`, { method: 'POST' }),

  sendDecision: ({ session_id, node_id, ...body }: HitlDecision) =>
    body.action === 'pause' || body.action === 'resume'
      ? apiFetch<void>(`/api/sessions/${session_id}/${body.action}`, { method: 'POST' })
      : apiFetch<void>(`/api/graph/${session_id}/node/${node_id}/action`, {
          method: 'POST',
          body: JSON.stringify(body),
        }),

  getGraph: (id: string) => apiFetch<GraphData>(`/api/graph/${id}`),

  getNode: (sessionId: string, nodeId: string) =>
    apiFetch<RawNode>(`/api/graph/${sessionId}/node/${nodeId}`),

  getSubgraph: (sessionId: string, nodeId: string) =>
    apiFetch<GraphData>(`/api/graph/${sessionId}/subgraph/${nodeId}`),
};
