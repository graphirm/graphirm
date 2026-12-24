import { useState, type FormEvent } from 'react';
import { getSignOutReason, saveApiKey } from '../api/apiKey';
import { checkApiKey } from '../api/client';
import styles from './SignIn.module.css';

const REFUSED = 'The server did not accept this key.';

export function SignIn() {
  const [key, setKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(() =>
    getSignOutReason() === 'refused' ? 'The server no longer accepts the saved key. Enter the current one.' : '',
  );

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const entered = key.trim();
    if (!entered || busy) return;
    setBusy(true);
    setError('');
    const result = await checkApiKey(entered);
    setBusy(false);
    if (result === 'ok') saveApiKey(entered);
    else setError(result === 'refused' ? REFUSED : 'The server did not answer. Try again in a moment.');
  };

  return (
    <main className={styles.page}>
      <form className={styles.box} onSubmit={event => void submit(event)}>
        <h1 className={styles.title}>graphirm</h1>
        <label className={styles.label} htmlFor="api-key">
          API key
        </label>
        <input
          id="api-key"
          className={styles.input}
          type="password"
          autoComplete="current-password"
          autoCapitalize="none"
          spellCheck={false}
          autoFocus
          value={key}
          onChange={event => setKey(event.target.value)}
          aria-describedby="api-key-help"
        />
        <p id="api-key-help" className={styles.help}>
          The value of GRAPHIRM_API_KEY on the server. This browser remembers it until you sign out.
        </p>
        <p className={styles.error} role="alert">
          {error}
        </p>
        <button type="submit" className={styles.submit} disabled={busy || key.trim() === ''}>
          {busy ? 'Checking…' : 'Sign in'}
        </button>
      </form>
    </main>
  );
}
