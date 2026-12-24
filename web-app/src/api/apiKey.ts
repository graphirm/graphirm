/** The server's key, typed in once and kept in this browser until "Sign out" or until the server refuses it. */
const STORAGE_KEY = 'graphirm-api-key';

export type SignOutReason = 'signed-out' | 'refused';

const listeners = new Set<() => void>();
let reason: SignOutReason | null = null;
/** Used when the browser has no storage, for example with storage blocked. */
let memoryKey = '';

function changed(): void {
  for (const listener of listeners) listener();
}

export function getApiKey(): string {
  try {
    return localStorage.getItem(STORAGE_KEY) ?? memoryKey;
  } catch {
    return memoryKey;
  }
}

export function saveApiKey(key: string): void {
  memoryKey = key;
  reason = null;
  try {
    localStorage.setItem(STORAGE_KEY, key);
  } catch {
    /* kept in memory until the page closes */
  }
  changed();
}

export function signOut(why: SignOutReason = 'signed-out'): void {
  memoryKey = '';
  reason = why;
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* nothing was stored */
  }
  changed();
}

/** Call when the server answered 401. A late answer to an older key does not sign a newer one out. */
export function keyRefused(usedKey: string): void {
  if (usedKey === getApiKey()) signOut('refused');
}

export function getSignOutReason(): SignOutReason | null {
  return reason;
}

/** Runs `listener` after each change, including one made in another tab. */
export function onApiKeyChange(listener: () => void): () => void {
  const fromOtherTab = (event: StorageEvent) => {
    if (event.key !== STORAGE_KEY && event.key !== null) return;
    memoryKey = '';
    listener();
  };
  listeners.add(listener);
  window.addEventListener('storage', fromOtherTab);
  return () => {
    listeners.delete(listener);
    window.removeEventListener('storage', fromOtherTab);
  };
}
