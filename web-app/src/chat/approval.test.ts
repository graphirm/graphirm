import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cardAfterAnswer, cardAfterCheck, editedArguments } from './approval.ts';

const card = (node_id: string) => ({
  node_id,
  tool_name: 'bash',
  arguments: { command: 'ls' },
  is_pause: false,
  session_id: 's1',
});

test('a waiting approval shows after a reload', () => {
  const waiting = card('n1');
  assert.equal(cardAfterCheck(null, null, waiting), waiting);
});

test('a card that was answered elsewhere goes away', () => {
  const old = card('n1');
  assert.equal(cardAfterCheck(old, old, null), null);
});

test('a card that arrived while asking stays', () => {
  const newer = card('n2');
  assert.equal(cardAfterCheck(null, newer, null), newer);
});

test('answering one card does not remove the next', () => {
  const next = card('n2');
  assert.equal(cardAfterAnswer(card('n1'), 'n1'), null);
  assert.equal(cardAfterAnswer(next, 'n1'), next);
});

test('edited arguments are sent as JSON, not as text', () => {
  assert.deepEqual(editedArguments('{"command":"pwd"}', { command: 'ls' }), { command: 'pwd' });
  assert.throws(() => editedArguments('{"command":', { command: 'ls' }));
  assert.equal(editedArguments('plain', 'text'), 'plain');
});
