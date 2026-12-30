/** Cross-page actions — avoids circular imports with chat/kb modules. */
import { state } from './state.js';
import { navigate } from './nav.js';

export function askAboutFile(name) {
  state.targetFile = name;
  navigate('chat');
  window.dispatchEvent(new CustomEvent('lumon:scope-file', { detail: { name } }));
}
