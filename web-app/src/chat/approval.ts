import type { PendingApproval } from '../types/graph';

/** What a human can answer to a waiting tool call. The server runs the original arguments on `approve`. */
export type ApprovalAnswer =
  | { action: 'approve' }
  | { action: 'reject'; reason?: string }
  | { action: 'modify'; modified_args: unknown };

/** Arguments as edited in the card. Throws when they are not JSON, unless they were plain text to begin with. */
export function editedArguments(text: string, original: PendingApproval['arguments']): unknown {
  return typeof original === 'string' ? text : JSON.parse(text);
}

/**
 * The card to show once the server has said what waits. `before` was on screen when we asked, `now` is on screen
 * when the answer arrives. A card that came in between is newer than the answer, so it stays.
 */
export function cardAfterCheck(
  before: PendingApproval | null,
  now: PendingApproval | null,
  reported: PendingApproval | null,
): PendingApproval | null {
  return now === before ? reported : now;
}

/** The card to show once `nodeId` is answered. The next request can arrive before the answer returns, so keep that. */
export function cardAfterAnswer(now: PendingApproval | null, nodeId: string): PendingApproval | null {
  return now?.node_id === nodeId ? null : now;
}
