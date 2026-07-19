import * as api from '../api.js';
import { state, persistSession, newSession, SUGGESTIONS } from '../state.js';
import { esc, md } from '../components/markdown.js';
import { toast } from '../components/toast.js';
import { openKnowledgeDoc } from '../nav.js';

let msgsEl, qEl, sendBtn, traceEl, sessionsEl, stageEl, scopeEl;
let queryHistory = [];
let historyIndex = -1;

export function initChat() {
  msgsEl = document.getElementById('msgs');
  qEl = document.getElementById('question');
  sendBtn = document.getElementById('send');
  traceEl = document.getElementById('trace-panel');
  sessionsEl = document.getElementById('sessions-list');
  stageEl = document.getElementById('chat-stage');
  scopeEl = document.getElementById('scope-row');

  document.getElementById('sess-new')?.addEventListener('click', startNewChat);
  document.getElementById('chat-collection')?.addEventListener('change', e => {
    state.scopeCollection = e.target.value;
    updateScopeRow();
  });
  document.getElementById('export-chat')?.addEventListener('click', () => exportChat('md'));
  qEl?.addEventListener('input', resizeInput);
  qEl?.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  });
  sendBtn?.addEventListener('click', send);

  renderSuggestions();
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

function renderSuggestions() {
  const box = document.getElementById('chips');
  if (!box) return;
  box.innerHTML = SUGGESTIONS.map(q =>
    `<button type="button" class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join('');
  box.querySelectorAll('.chip').forEach(btn => {
    btn.addEventListener('click', () => { qEl.value = btn.dataset.q; send(); });
  });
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
        <div class="sess-title">${esc(s.title || s.preview || 'New chat')}</div>
        <div class="sess-date">${esc(formatRelativeDate(s.updated_at))}</div>
      </div>`).join('');
    sessionsEl.querySelectorAll('.sess-item').forEach(el => {
      el.addEventListener('click', () => switchSession(el.dataset.id));
    });
  } catch { /* ignore */ }
}

async function switchSession(id) {
  if (id === state.sessionId) return;
  state.sessionId = id;
  persistSession();
  msgsEl.innerHTML = '';
  traceEl.innerHTML = '<h3>Retrieval trace</h3><div class="trace-empty">Send a message to see retrieved chunks.</div>';
  await loadChatHistory();
  await loadSessions();
}

async function startNewChat() {
  newSession();
  msgsEl.innerHTML = `<div class="welcome" id="welcome">
    <div class="welcome-icon"><i class="ti ti-sparkles"></i></div>
    <h2>Ask your documents</h2>
    <p>Upload files in Knowledge base, then ask anything.</p>
    <div class="chips" id="chips"></div></div>`;
  renderSuggestions();
  traceEl.innerHTML = '<h3>Retrieval trace</h3><div class="trace-empty">Send a message to see retrieved chunks.</div>';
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
    scope_files: [...state.scopeFiles],
    scope_collection: state.scopeFiles.size ? null : (collection || null),
    scope_tags: [],
  };
}

function updateScopeRow() {
  if (!scopeEl) return;
  const collection = state.scopeCollection || document.getElementById('chat-collection')?.value;
  const parts = [];
  if (state.scopeFiles.size) {
    parts.push(`Searching: ${[...state.scopeFiles].join(', ')}`);
  } else if (collection) {
    parts.push(`Searching: ${collection}`);
  }
  const s = state.settingsData?.values;
  if (s) {
    if (s.vector_top_k) parts.push(`top-k ${s.vector_top_k}`);
    if (s.rerank_top_k) parts.push(`rerank ${s.rerank_top_k}`);
  }
  scopeEl.textContent = parts.length ? parts.join(' · ') : '';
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

function renderTrace(debug) {
  if (!traceEl || !debug) return;
  const hits = debug.hits || [];
  const ms = debug.retrieve_ms != null ? `${Math.round(debug.retrieve_ms)}ms` : '';
  if (!hits.length) {
    traceEl.innerHTML = `<h3>Retrieval trace${ms ? ` · ${ms}` : ''}</h3>
      <div class="trace-empty">No chunks retrieved.</div>`;
    return;
  }
  const maxScore = Math.max(...hits.map(h => h.score || 0), 0.01);
  traceEl.innerHTML = `<h3>Retrieval trace · ${ms}</h3>` + hits.map(h => {
    const name = h.rel_path || h.source || '?';
    const pct = Math.round(((h.score || 0) / maxScore) * 100);
    return `<div class="hit">
      <div class="fn">${esc(name)} <span>${(h.score ?? 0).toFixed(2)}</span></div>
      <div class="snip">"${esc(h.text_preview || '')}"</div>
      <div class="scorebar"><i style="width:${pct}%"></i></div>
    </div>`;
  }).join('');
}

function citeLabel(s) {
  const name = s.rel_path || s.file || '?';
  const idx = s.chunk_index != null ? ` · #${s.chunk_index}` : (s.page ? ` · p.${s.page}` : '');
  return `${name}${idx}`;
}

function addMsg(role, text, sources, debug, llmError) {
  const el = document.createElement('div');
  el.className = `msg ${role === 'user' ? 'user' : 'ai'}`;
  if (role !== 'user') el.dataset.plainText = text;

  const cites = sources?.length ? `<div class="cites">${sources.map((s, i) =>
    `<span class="cite" data-idx="${i}">${esc(citeLabel(s))}</span>`).join('')}</div>` : '';

  el.innerHTML = role === 'user'
    ? `<div class="role">You</div>${esc(text)}`
    : `<div class="role">Lumon</div><div class="bubble">${md(text)}</div>${cites}
       ${llmError ? `<div class="meta-warn">Model: ${esc(llmError)}</div>` : ''}`;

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
  streamEl.innerHTML = '<div class="role">Lumon</div><div class="bubble"></div><div class="cites"></div>';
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
  const sel = document.getElementById('chat-collection');
  if (!sel) return;
  sel.innerHTML = '<option value="">All collections</option>' +
    collections.map(c => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join('');
}
