import * as api from './api.js';
import { state } from './state.js';
import { initToast } from './components/toast.js';
import { navigate } from './nav.js';
import { initChat, onHealthChange, loadSessions, populateCollections, refreshScopeRow } from './pages/chat.js';
import { initKnowledgeBase, loadFiles } from './pages/knowledge-base.js';
import { initSettings, loadSettings } from './pages/settings.js';

const dot = document.getElementById('sdot');

function applyHealth(body) {
  const status = body?.status || 'offline';
  state.healthStatus = status;
  if (status === 'ready') dot.className = 'sdot on';
  else if (status === 'indexing') dot.className = 'sdot indexing';
  else if (status === 'degraded') dot.className = 'sdot loading';
  else dot.className = 'sdot';
  dot.title = status === 'ready' ? 'Ready' : status === 'indexing' ? 'Indexing…' : status;
  onHealthChange(status);
}

async function health() {
  try {
    const body = await api.getHealth();
    applyHealth(body);
    if (['ready', 'indexing', 'degraded'].includes(body?.status)) {
      loadFiles();
    } else {
      setTimeout(health, 3000);
    }
  } catch {
    applyHealth({ status: 'offline' });
    setTimeout(health, 3000);
  }
}

async function initNav() {
  document.querySelectorAll('.rbtn[data-page]').forEach(btn => {
    btn.addEventListener('click', () => {
      navigate(btn.dataset.page);
      if (btn.dataset.page === 'settings') loadSettings();
      if (btn.dataset.page === 'kb') loadFiles();
      if (btn.dataset.page === 'chat') loadSessions();
    });
  });
}

async function initCollections() {
  try {
    const { collections = [] } = await api.getCollections();
    populateCollections(collections);
  } catch { /* ignore */ }
}

initToast();
initNav();
initChat();
initKnowledgeBase();
initSettings();
navigate('chat');
health();
loadSettings().then(() => refreshScopeRow());
initCollections();
