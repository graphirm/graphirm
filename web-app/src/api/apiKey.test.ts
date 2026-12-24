import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';
import { JSDOM } from 'jsdom';
import {
  getApiKey,
  getSignOutReason,
  keyRefused,
  onApiKeyChange,
  saveApiKey,
  signOut,
} from './apiKey.ts';

let window: JSDOM['window'];

beforeEach(() => {
  window = new JSDOM('', { url: 'http://127.0.0.1:5555/' }).window;
  Object.assign(globalThis, { window });
  Object.defineProperty(globalThis, 'localStorage', {
    value: window.localStorage,
    configurable: true,
  });
  signOut();
});

test('a saved key survives a reload and is forgotten on sign-out', () => {
  saveApiKey('k1');
  assert.equal(getApiKey(), 'k1');
  assert.equal(window.localStorage.getItem('graphirm-api-key'), 'k1');
  signOut();
  assert.equal(getApiKey(), '');
  assert.equal(window.localStorage.length, 0);
  assert.equal(getSignOutReason(), 'signed-out');
});

test('a refused key signs out, but a late refusal of an older key does not', () => {
  saveApiKey('new');
  keyRefused('old');
  assert.equal(getApiKey(), 'new');
  keyRefused('new');
  assert.equal(getApiKey(), '');
  assert.equal(getSignOutReason(), 'refused');
});

test('the key works for this page when storage is blocked', () => {
  Object.defineProperty(globalThis, 'localStorage', {
    get() {
      throw new Error('blocked');
    },
    configurable: true,
  });
  saveApiKey('k1');
  assert.equal(getApiKey(), 'k1');
  signOut();
  assert.equal(getApiKey(), '');
});

test('listeners hear changes here and in another tab, until removed', () => {
  let calls = 0;
  const stop = onApiKeyChange(() => (calls += 1));
  saveApiKey('k1');
  assert.equal(calls, 1);
  window.localStorage.removeItem('graphirm-api-key');
  window.dispatchEvent(new window.StorageEvent('storage', { key: 'graphirm-api-key' }));
  assert.equal(calls, 2);
  assert.equal(getApiKey(), '');
  window.dispatchEvent(new window.StorageEvent('storage', { key: 'graphirm-theme' }));
  assert.equal(calls, 2);
  stop();
  signOut();
  assert.equal(calls, 2);
});
