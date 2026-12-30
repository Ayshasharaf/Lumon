import * as api from './api.js';
import { state } from './state.js';
import { initToast } from './components/toast.js';
import { navigate } from './nav.js';
import { initChat, onHealthChange, loadSessions, populateCollections, refreshScopeRow } from './pages/chat.js';
import { initKnowledgeBase, loadFiles } from './pages/knowledge-base.js';
import { initSettings, loadSettings } from './pages/settings.js';
import { initKbPanels } from './components/split-panels.js';

function applyHealth(body) {
  const status = body?.status || 'offline';
  state.healthStatus = status;
  const dot = document.getElementById('sdot');
  if (dot) {
    if (status === 'ready') dot.className = 'sdot on';
    else if (status === 'indexing') dot.className = 'sdot indexing';
    else if (status === 'degraded') dot.className = 'sdot loading';
    else dot.className = 'sdot';
    dot.title = status === 'ready' ? 'Ready' : status === 'indexing' ? 'Indexing…' : status;
  }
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

function initNav() {
  document.addEventListener('click', e => {
    const btn = e.target.closest('.rbtn[data-page]');
    if (!btn) return;
    e.preventDefault();
    const page = btn.dataset.page;
    navigate(page);
    if (page === 'settings') loadSettings();
    if (page === 'kb') loadFiles();
    if (page === 'chat') loadSessions();
  });
}

async function initCollections() {
  try {
    const { collections = [] } = await api.getCollections();
    populateCollections(collections);
  } catch { /* ignore */ }
}

function boot() {
  try { initToast(); } catch (e) { console.error('Lumon: toast init failed', e); }
  try { initNav(); } catch (e) { console.error('Lumon: nav init failed', e); }
  try { initChat(); } catch (e) { console.error('Lumon: chat init failed', e); }
  try { initKnowledgeBase(); } catch (e) { console.error('Lumon: kb init failed', e); }
  try { initKbPanels(); } catch (e) { console.error('Lumon: kb panels init failed', e); }
  try { initSettings(); } catch (e) { console.error('Lumon: settings init failed', e); }
  navigate('chat');
  health();
  loadSettings().then(() => refreshScopeRow()).catch(() => {});
  initCollections();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
