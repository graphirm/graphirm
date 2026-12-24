import { useSyncExternalStore, type ReactNode } from 'react';
import { getApiKey, onApiKeyChange } from '../api/apiKey';
import { SignIn } from './SignIn';

/** Shows the sign-in box until this browser has a key. Signing out unmounts the app, which closes its event stream. */
export function AuthGate({ children }: { children: ReactNode }) {
  const signedIn = useSyncExternalStore(onApiKeyChange, () => getApiKey() !== '');
  return signedIn ? children : <SignIn />;
}
