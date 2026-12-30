function uuid() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => {
    const r = (Math.random() * 16) | 0;
    return (c === 'x' ? r : (r & 0x3) | 0x8).toString(16);
  });
}

function readStore(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStore(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch { /* private mode / blocked */ }
}

export const state = {
  sessionId: readStore('lumon_session') || uuid(),
  scopeCollection: '',
  settingsData: null,
  settingsSnapshot: null,
  allFiles: [],
  targetFile: null,
  busy: false,
  currentPage: 'chat',
  kbPendingOpen: null,
  healthStatus: 'offline',
  selectedDoc: null,
  collections: [],
};

export function persistSession() {
  writeStore('lumon_session', state.sessionId);
}

export function newSession() {
  state.sessionId = uuid();
  persistSession();
}

export function setPage(name) {
  state.currentPage = name;
}

export const SETTINGS_SECTIONS = {
  models: ['llm'],
  chunking: ['chunking', 'ocr'],
  retrieval: ['embedding', 'reranker', 'retrieval'],
};
