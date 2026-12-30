import * as api from '../api.js';
import { state, persistSession, newSession } from '../state.js';
import { esc, md } from '../components/markdown.js';
import { toast } from '../components/toast.js';
import { openKnowledgeDoc } from '../nav.js';
import { clientLabel, getCollectionHint } from '../prompts.js';
import { initChatPanels } from '../components/split-panels.js';

let msgsEl, qEl, sendBtn, traceEl, sessionsEl, stageEl, scopeEl;
let tracePanelCtrl = null;

const TRACE_EMPTY = '<div class="trace-empty">Send a message to see retrieved passages.</div>';

export function initChat() {
  try {
    _initChatCore();
  } catch (err) {
    console.error('Lumon UI: chat init failed', err);
  }
}

function _initChatCore() {
  msgsEl = document.getElementById('msgs');
  qEl = document.getElementById('question');
  sendBtn = document.getElementById('send');
  traceEl = document.getElementById('trace-content');
  sessionsEl = document.getElementById('sessions-list');
  stageEl = document.getElementById('chat-stage');
  scopeEl = document.getElementById('scope-row');

  tracePanelCtrl = initChatPanels();

  const sourcesBtn = document.getElementById('open-sources');
  const chatsBtn = document.getElementById('open-chats');

  sourcesBtn?.addEventListener('click', e => {
    e.preventDefault();
    tracePanelCtrl?.toggle();
  });
  chatsBtn?.addEventListener('click', e => {
    e.preventDefault();
    tracePanelCtrl?.sessions?.toggle();
  });

  const tracePanel = document.getElementById('trace-panel');
  const sessionsPanel = document.getElementById('sessions-panel');

  tracePanel?.addEventListener('paneltoggle', e => {
    const open = e.detail.open;
    if (sourcesBtn) {
      sourcesBtn.classList.toggle('active', open);
      sourcesBtn.title = open ? 'Hide sources panel' : 'Show sources panel';
    }
  });
  sessionsPanel?.addEventListener('paneltoggle', e => {
    const open = e.detail.open;
    if (chatsBtn) {
      chatsBtn.classList.toggle('active', open);
      chatsBtn.title = open ? 'Hide chats panel' : 'Show chats panel';
    }
  });

  if (tracePanelCtrl?.isOpen()) {
    sourcesBtn?.classList.add('active');
    sourcesBtn.title = 'Hide sources panel';
  }
  if (tracePanelCtrl?.sessions?.isOpen()) {
    chatsBtn?.classList.add('active');
    chatsBtn.title = 'Hide chats panel';
  }

  window.addEventListener('lumon:scope-file', e => {
    const name = e.detail?.name;
    if (!name) return;
    updateScopeRow();
    const short = name.split('/').pop();
    if (qEl) {
      qEl.placeholder = `Ask about ${short}…`;
      qEl.focus();
    }
  });

  document.getElementById('sess-new')?.addEventListener('click', startNewChat);
  document.getElementById('chat-collection')?.addEventListener('change', e => {
    state.scopeCollection = e.target.value;
    updateScopeRow();
    updateClientBanner();
    updateWelcome();
  });
  document.getElementById('export-chat')?.addEventListener('click', () => exportChat('md'));
  qEl?.addEventListener('input', resizeInput);
  qEl?.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  });
  sendBtn?.addEventListener('click', send);

  updateClientBanner();
  loadSessions();
  loadChatHistory();
}

export function onHealthChange(status) {
  if (sendBtn && !state.busy) {
    sendBtn.disabled = !['ready', 'indexing', 'degraded'].includes(status);
  }
}

function resizeInput() {
  qEl.style.height = 'auto';
  qEl.style.height = `${Math.min(qEl.scrollHeight, 120)}px`;
}

function activeCollection() {
  return state.scopeCollection || document.getElementById('chat-collection')?.value || '';
}

function collectionFileCount(name) {
  const c = state.collections.find(x => x.name === name);
  return c?.file_count;
}

function updateClientBanner() {
  const banner = document.getElementById('client-banner');
  if (!banner) return;
  const collection = activeCollection();
  if (!collection) {
    banner.classList.add('hidden');
    banner.textContent = '';
    return;
  }
  const label = clientLabel(collection);
  const hint = getCollectionHint(collection, collectionFileCount(collection));
  banner.classList.remove('hidden');
  banner.innerHTML = `<span class="client-tag">${esc(label)}</span><span class="client-hint">${esc(hint)}</span>`;
}

function welcomeHtml() {
  const collection = activeCollection();
  const title = collection ? `Ask about ${clientLabel(collection)}` : 'Ask your documents';
  const hint = collection
    ? getCollectionHint(collection, collectionFileCount(collection))
    : 'Upload files in Knowledge base, then type your question below.';
  return `<div class="welcome" id="welcome">
    <div class="welcome-icon"><i class="ti ti-sparkles"></i></div>
    <h2>${esc(title)}</h2>
    <p id="welcome-hint">${esc(hint)}</p></div>`;
}

function updateWelcome() {
  const welcome = document.getElementById('welcome');
  if (!welcome) return;
  const collection = activeCollection();
  welcome.querySelector('h2').textContent = collection
    ? `Ask about ${clientLabel(collection)}`
    : 'Ask your documents';
  const hintEl = document.getElementById('welcome-hint');
  if (hintEl) {
    hintEl.textContent = collection
      ? getCollectionHint(collection, collectionFileCount(collection))
      : 'Upload files in Knowledge base, then type your question below.';
  }
}

function clearTrace() {
  if (traceEl) traceEl.innerHTML = TRACE_EMPTY;
}

async function copyMessageText(el) {
  const text = el?.dataset?.plainText || el?.querySelector('.bubble')?.textContent || '';
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    toast('Copied', 'ok');
  } catch {
    toast('Could not copy', 'err');
  }
}

function hideWelcome() {
  document.getElementById('welcome')?.remove();
}

function formatRelativeDate(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  const now = new Date();
  const diff = now - d;
  if (diff < 86400000 && d.getDate() === now.getDate()) {
    return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  }
  if (diff < 172800000) return 'Yesterday';
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

export async function loadSessions() {
  try {
    const { sessions = [] } = await api.getChatSessions();
    if (!sessionsEl) return;
    sessionsEl.innerHTML = sessions.map(s => `
      <div class="sess-item${s.session_id === state.sessionId ? ' active' : ''}" data-id="${esc(s.session_id)}">
        <div class="sess-body">
          <div class="sess-title">${esc(s.title || s.preview || 'New chat')}</div>
          <div class="sess-date">${esc(formatRelativeDate(s.updated_at))}</div>
        </div>
        <button type="button" class="sess-del" title="Delete chat" aria-label="Delete chat">
          <i class="ti ti-trash"></i>
        </button>
      </div>`).join('');
    sessionsEl.querySelectorAll('.sess-item').forEach(el => {
      el.addEventListener('click', () => switchSession(el.dataset.id));
      el.querySelector('.sess-del')?.addEventListener('click', e => {
        e.stopPropagation();
        deleteSession(el.dataset.id);
      });
    });
  } catch { /* ignore */ }
}

async function switchSession(id) {
  if (id === state.sessionId) return;
  state.sessionId = id;
  persistSession();
  msgsEl.innerHTML = '';
  clearTrace();
  await loadChatHistory();
  await loadSessions();
}

async function deleteSession(id) {
  const title = sessionsEl?.querySelector(`.sess-item[data-id="${CSS.escape(id)}"] .sess-title`)?.textContent?.trim()
    || 'this chat';
  if (!confirm(`Delete "${title}"? This cannot be undone.`)) return;
  try {
    await api.deleteChat(id);
    if (id === state.sessionId) {
      newSession();
      msgsEl.innerHTML = welcomeHtml();
      clearTrace();
      setStage('');
    }
    await loadSessions();
    toast('Chat deleted', 'ok');
  } catch (e) {
    toast(e.message || 'Could not delete chat', 'err');
  }
}

async function startNewChat() {
  newSession();
  msgsEl.innerHTML = welcomeHtml();
  clearTrace();
  setStage('');
  await loadSessions();
}

async function loadChatHistory() {
  try {
    const { messages = [] } = await api.getChat(state.sessionId);
    if (!messages.length) return;
    hideWelcome();
    for (const m of messages) {
      if (m.role === 'user') addMsg('user', m.content);
      else addMsg('assistant', m.content, m.sources, m.debug, null);
    }
    const last = [...messages].reverse().find(m => m.role === 'assistant' && m.debug);
    if (last?.debug) renderTrace(last.debug);
  } catch { /* ignore */ }
}

function askBody(q) {
  const collection = state.scopeCollection || document.getElementById('chat-collection')?.value || '';
  return {
    question: q,
    target_file: state.targetFile,
    session_id: state.sessionId,
    scope_collection: state.targetFile ? null : (collection || null),
    scope_tags: [],
  };
}

function updateScopeRow() {
  if (!scopeEl) return;
  const collection = activeCollection();
  if (state.targetFile) {
    scopeEl.textContent = `File: ${state.targetFile.split('/').pop()}`;
  } else if (collection) {
    scopeEl.textContent = `Folder: ${collection}`;
  } else {
    scopeEl.textContent = '';
  }
}

export function refreshScopeRow() {
  updateScopeRow();
}

function setStage(label) {
  const row = document.getElementById('stage-row');
  if (!stageEl || !row) return;
  stageEl.textContent = label || '';
  row.classList.toggle('active', !!label);
}

function renderDidYouMeanChips(container, debug) {
  if (!container || !debug) return;
  const items = debug.did_you_mean?.length ? debug.did_you_mean : (debug.query?.did_you_mean || []);
  if (!items.length) return;
  const row = document.createElement('div');
  row.className = 'dym-row';
  row.innerHTML = `<span class="dym-label">Did you mean:</span>` +
    items.map(q => `<button type="button" class="chip dym-chip" data-q="${esc(q)}">${esc(q)}</button>`).join('');
  container.appendChild(row);
  row.querySelectorAll('.dym-chip').forEach(btn => {
    btn.addEventListener('click', () => { qEl.value = btn.dataset.q; send(); });
  });
}

function renderTrace(debug) {
  if (!traceEl || !debug) return;
  if (debug.hits?.length) tracePanelCtrl?.setOpen(true);

  const hits = debug.hits || [];
  const ms = debug.retrieve_ms != null ? `${Math.round(debug.retrieve_ms)}ms` : '';
  const q = debug.query;
  const hints = debug.empty_hints?.length ? debug.empty_hints : (q?.empty_hints || []);
  const dym = debug.did_you_mean?.length ? debug.did_you_mean : (q?.did_you_mean || []);

  let queryBlock = '';
  if (q?.search_query) {
    const parts = [];
    if (q.spell_changes?.length) parts.push(`Spelling: ${q.spell_changes.join(', ')}`);
    if (q.rewritten) parts.push(`Rewritten: ${q.rewritten}`);
    if (q.retried) parts.push('Re-searched');
    if (q.scope_fallback) parts.push('Scope expanded');
    if (q.multi_queries?.length) parts.push(`${q.multi_queries.length} extra queries`);
    if (q.agent_steps?.length) parts.push(`Agent: ${q.agent_steps.length} extra search(es)`);
    if (q.topic_shift) parts.push('New topic');
    queryBlock = `<div class="trace-query">
      <div class="trace-q-label">Search</div>
      <div class="trace-q-val">${esc(q.search_query)}</div>
      ${parts.length ? `<div class="trace-q-meta">${esc(parts.join(' · '))}</div>` : ''}
    </div>`;
  }

  let hintBlock = '';
  if (hints.length) {
    hintBlock = `<div class="trace-hints">${hints.map(h =>
      `<div class="trace-hint">• ${esc(String(h).replace(/\*\*/g, ''))}</div>`).join('')}</div>`;
  }

  let dymBlock = '';
  if (dym.length) {
    dymBlock = `<div class="trace-dym"><span class="dym-label">Try:</span>` +
      dym.map(s => `<button type="button" class="chip dym-chip" data-q="${esc(s)}">${esc(s)}</button>`).join('') +
      `</div>`;
  }

  if (!hits.length) {
    traceEl.innerHTML = `${queryBlock}${hintBlock}${dymBlock}
      <div class="trace-empty">No passages retrieved${ms ? ` · ${ms}` : ''}.</div>`;
    traceEl.querySelectorAll('.dym-chip').forEach(btn => {
      btn.addEventListener('click', () => { qEl.value = btn.dataset.q; send(); });
    });
    return;
  }
  const maxScore = Math.max(...hits.map(h => h.score || 0), 0.01);
  traceEl.innerHTML = `${queryBlock}` + hits.map(h => {
    const name = h.rel_path || h.source || '?';
    const pct = Math.round(((h.score || 0) / maxScore) * 100);
    return `<div class="hit">
      <div class="fn">${esc(name.split('/').pop())} <span>${(h.score ?? 0).toFixed(2)}</span></div>
      <div class="snip">"${esc(h.text_preview || '')}"</div>
      <div class="scorebar"><i style="width:${pct}%"></i></div>
    </div>`;
  }).join('') + (ms ? `<div class="trace-meta">${esc(ms)}</div>` : '');
}

function citeLabel(s) {
  const name = s.rel_path || s.file || '?';
  const base = name.split('/').pop();
  const idx = s.chunk_index != null ? ` · #${s.chunk_index}` : (s.page ? ` · p.${s.page}` : '');
  return `${base}${idx}`;
}

function addMsg(role, text, sources, debug, llmError) {
  const el = document.createElement('div');
  el.className = `msg ${role === 'user' ? 'user' : 'ai'}`;
  if (role !== 'user') el.dataset.plainText = text;

  const cites = sources?.length ? `<div class="cites">${sources.map((s, i) =>
    `<span class="cite" data-idx="${i}">${esc(citeLabel(s))}</span>`).join('')}</div>` : '';

  el.innerHTML = role === 'user'
    ? `<div class="role">You</div>${esc(text)}`
    : `<div class="msg-actions"><div class="role">Assistant</div><button type="button" class="copy-btn" title="Copy text">Copy</button></div>` +
      `<div class="bubble">${md(text)}</div>${cites}` +
      `${llmError ? `<div class="meta-warn">Model: ${esc(llmError)}</div>` : ''}`;

  if (role !== 'user') {
    el.querySelector('.copy-btn')?.addEventListener('click', () => copyMessageText(el));
  }

  if (role !== 'user') renderDidYouMeanChips(el, debug);

  el.querySelectorAll('.cite').forEach(citeEl => {
    citeEl.addEventListener('click', () => {
      const s = sources[+citeEl.dataset.idx];
      if (!s) return;
      openKnowledgeDoc(s.rel_path || s.file, s.chunk_index);
    });
  });

  msgsEl.appendChild(el);
  msgsEl.scrollTop = msgsEl.scrollHeight;
  if (debug) renderTrace(debug);
  return el;
}

async function send() {
  const q = qEl.value.trim();
  if (!q || state.busy) return;
  hideWelcome();
  addMsg('user', q);
  qEl.value = '';
  resizeInput();

  state.busy = true;
  sendBtn.disabled = true;
  setStage('Searching documents…');

  const body = askBody(q);
  const enrich = /task|assign|action item|deadline/i.test(q);

  const streamEl = document.createElement('div');
  streamEl.className = 'msg ai';
  streamEl.innerHTML =
    '<div class="msg-actions"><div class="role">Assistant</div><button type="button" class="copy-btn" title="Copy text">Copy</button></div>' +
    '<div class="bubble"></div><div class="cites"></div>';
  msgsEl.appendChild(streamEl);
  const bub = streamEl.querySelector('.bubble');
  const citesEl = streamEl.querySelector('.cites');
  let answer = '', sources = [], debug = null, llmError = null;

  try {
    const res = await api.askStream(body, { enrich });
    if (!res.ok) throw new Error('stream_failed');

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const evt = JSON.parse(line.slice(6));
          if (evt.type === 'stage') {
            setStage(evt.label || '');
          } else if (evt.type === 'meta') {
            if (evt.session_id) { state.sessionId = evt.session_id; persistSession(); }
            sources = evt.sources || [];
            debug = evt.debug || null;
            if (debug) renderTrace(debug);
            if (sources.length) {
              citesEl.innerHTML = sources.map((s, i) =>
                `<span class="cite" data-idx="${i}">${esc(citeLabel(s))}</span>`).join('');
              citesEl.querySelectorAll('.cite').forEach(citeEl => {
                citeEl.addEventListener('click', () => {
                  const s = sources[+citeEl.dataset.idx];
                  openKnowledgeDoc(s.rel_path || s.file, s.chunk_index);
                });
              });
            }
          } else if (evt.type === 'token') {
            answer += evt.text;
            bub.innerHTML = md(answer);
            msgsEl.scrollTop = msgsEl.scrollHeight;
          } else if (evt.type === 'done') {
            answer = evt.answer || answer;
            llmError = evt.llm_error;
            bub.innerHTML = md(answer);
            streamEl.dataset.plainText = answer;
          } else if (evt.type === 'error') {
            answer = evt.message || 'Error';
            bub.innerHTML = md(answer);
          }
        } catch { /* skip malformed */ }
      }
    }
    if (!answer) throw new Error('empty');
    if (llmError) {
      streamEl.insertAdjacentHTML('beforeend', `<div class="meta-warn">Model: ${esc(llmError)}</div>`);
    }
    renderDidYouMeanChips(streamEl, debug);
    streamEl.querySelector('.copy-btn')?.addEventListener('click', () => copyMessageText(streamEl));
    loadSessions();
  } catch {
    streamEl.remove();
    try {
      const d = await api.ask(body, { enrich });
      if (d.session_id) { state.sessionId = d.session_id; persistSession(); }
      addMsg('assistant', d.answer || 'No answer.', d.sources, d.debug, d.llm_error);
      loadSessions();
    } catch (e) {
      addMsg('assistant', `Could not get an answer. ${e.message || 'Check that your LLM is running in Settings.'}`);
    }
  } finally {
    state.targetFile = null;
    if (qEl) qEl.placeholder = 'Ask about your documents…';
    updateScopeRow();
    state.busy = false;
    setStage('');
    onHealthChange(state.healthStatus);
  }
}

async function exportChat(fmt) {
  try {
    const text = await api.exportChat(state.sessionId, fmt);
    const blob = new Blob([typeof text === 'string' ? text : JSON.stringify(text, null, 2)]);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `lumon-${state.sessionId.slice(0, 8)}.${fmt === 'json' ? 'json' : 'md'}`;
    a.click();
    toast('Exported', 'ok');
  } catch (e) {
    toast(e.message, 'err');
  }
}

export function populateCollections(collections) {
  state.collections = collections || [];
  const sel = document.getElementById('chat-collection');
  if (!sel) return;
  const cur = state.scopeCollection || sel.value;
  sel.innerHTML = '<option value="">All documents</option>' +
    state.collections.map(c =>
      `<option value="${esc(c.name)}"${c.name === cur ? ' selected' : ''}>${esc(c.name)}${c.file_count ? ` (${c.file_count})` : ''}</option>`
    ).join('');
  if (cur) state.scopeCollection = cur;
  updateClientBanner();
  updateWelcome();
  updateScopeRow();
}
