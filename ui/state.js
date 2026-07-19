export const state = {
  sessionId: localStorage.getItem('lumon_session') || crypto.randomUUID(),
  scopeFiles: new Set(),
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
  pollTimer: null,
};

export function persistSession() {
  localStorage.setItem('lumon_session', state.sessionId);
}

export function newSession() {
  state.sessionId = crypto.randomUUID();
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

export const SUGGESTIONS = [
  'What tasks are in my documents?',
  'Summarize the main topics',
  'List my files',
];
