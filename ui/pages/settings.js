import * as api from '../api.js';
import { state, SETTINGS_SECTIONS } from '../state.js';
import { esc } from '../components/markdown.js';
import { toast } from '../components/toast.js';

let container, reindexBanner, saveBtn, reindexBtn, testBtn, refreshModelsBtn, llmTestStatus;

const BOOL_SELECT_KEYS = new Set([
  'ocr_enabled', 'spellcheck_enabled', 'query_rewrite_enabled', 'reretrieval_enabled',
  'llm_intent_router_enabled', 'scope_fallback_enabled', 'multi_query_enabled',
  'llm_task_extraction_enabled', 'agentic_retrieval_enabled', 'agentic_tools_enabled',
  'cross_session_memory_enabled',
]);

let reindexStream = null;

export function initSettings() {
  container = document.getElementById('settings-container');
  reindexBanner = document.getElementById('reindex-banner');
  saveBtn = document.getElementById('settings-save');
  reindexBtn = document.getElementById('reindex-btn');
  testBtn = document.getElementById('llm-test-btn');
  refreshModelsBtn = document.getElementById('llm-refresh-models');
  llmTestStatus = document.getElementById('llm-test-status');

  saveBtn?.addEventListener('click', saveSettings);
  reindexBtn?.addEventListener('click', doReindex);
  document.getElementById('repair-orphans-btn')?.addEventListener('click', doRepairOrphans);
  testBtn?.addEventListener('click', testLlm);
  refreshModelsBtn?.addEventListener('click', () => refreshLlmModels());
  container?.addEventListener('input', updateReindexBanner);
  container?.addEventListener('change', updateReindexBanner);
}

export async function loadSettings() {
  try {
    state.settingsData = await api.getSettings();
    state.settingsData.values = {};
    for (const sec of state.settingsData.sections || []) {
      for (const f of sec.fields || []) {
        state.settingsData.values[f.key] = f.value;
      }
    }
    state.settingsSnapshot = snapshotValues(state.settingsData);
    renderSettings();
    updateReindexBanner();
    await refreshLlmModels({ quiet: true });
  } catch {
    toast('Could not load settings', 'err');
  }
}

function snapshotValues(data) {
  const snap = {};
  for (const sec of data.sections || []) {
    for (const f of sec.fields || []) {
      snap[f.key] = String(f.value ?? '');
    }
  }
  return snap;
}

function selectLabel(field, o) {
  if (BOOL_SELECT_KEYS.has(field.key)) return o === 'true' ? 'On' : 'Off';
  return o === '' ? 'Auto' : o;
}

function llmModelField(field) {
  const id = `set-${field.key}`;
  const hint = field.hint ? `<div class="hint">${esc(field.hint)}</div>` : '';
  const val = field.value ?? '';
  return `<div class="field field-llm-model" data-reindex="0">
    <div><label>${esc(field.label)}</label>${hint}
      <div class="hint">Pick from the list or type a custom model id</div></div>
    <div class="llm-model-wrap">
      <input id="${id}" data-key="${field.key}" type="text" value="${esc(val)}"
        list="llm-models-datalist" autocomplete="off" placeholder="e.g. qwen2.5-7b-instruct">
      <datalist id="llm-models-datalist"></datalist>
    </div></div>`;
}

function fieldInput(field) {
  if (field.key === 'llm_model') return llmModelField(field);

  const id = `set-${field.key}`;
  const hint = field.hint ? `<div class="hint">${esc(field.hint)}</div>` : '';
  const flag = field.requires_reindex ? '<div class="hint reindex-flag">Requires re-index</div>' : '';

  if (field.type === 'select') {
    const opts = (field.options || []).map(o => {
      const label = selectLabel(field, o);
      const cur = BOOL_SELECT_KEYS.has(field.key) ? String(field.value) : String(field.value ?? '');
      return `<option value="${esc(o)}"${cur === String(o) ? ' selected' : ''}>${esc(label)}</option>`;
    }).join('');
    return `<div class="field" data-reindex="${field.requires_reindex ? '1' : '0'}">
      <div><label>${esc(field.label)}</label>${hint}${flag}</div>
      <select id="${id}" data-key="${field.key}">${opts}</select></div>`;
  }

  if (field.type === 'bool') {
    const on = field.value === true || field.value === 'true';
    return `<div class="field" data-reindex="${field.requires_reindex ? '1' : '0'}">
      <div><label>${esc(field.label)}</label>${hint}${flag}</div>
      <div class="toggle${on ? ' on' : ''}" data-key="${field.key}" data-type="bool" tabindex="0">
        <div class="dot"></div></div></div>`;
  }

  if (field.type === 'range') {
    const val = field.value ?? field.min ?? 0;
    return `<div class="field" data-reindex="${field.requires_reindex ? '1' : '0'}">
      <div><label>${esc(field.label)}</label>${hint}${flag}</div>
      <div class="rangewrap">
        <input type="range" id="${id}" data-key="${field.key}" min="${field.min}" max="${field.max}" value="${val}">
        <span class="rangeval">${val}</span></div></div>`;
  }

  const type = field.type === 'password' ? 'password' : field.type === 'float' ? 'number' : field.type;
  const val = field.type === 'password' ? '' : (field.value ?? '');
  const ph = field.type === 'password' && field.value === '••••••••' ? 'placeholder="••••••••"' : '';
  return `<div class="field" data-reindex="${field.requires_reindex ? '1' : '0'}">
    <div><label>${esc(field.label)}</label>${hint}${flag}</div>
    <input id="${id}" data-key="${field.key}" type="${type}" value="${esc(val)}" ${ph}
      ${field.type === 'float' ? 'step="0.01"' : ''}
      ${field.min != null ? `min="${field.min}"` : ''}
      ${field.max != null ? `max="${field.max}"` : ''}></div>`;
}

function populateModelDatalist(models) {
  const list = document.getElementById('llm-models-datalist');
  if (!list) return;
  list.innerHTML = (models || []).map(m => `<option value="${esc(m)}">`).join('');
}

function llmFormValues() {
  return {
    llm_base_url: document.getElementById('set-llm_base_url')?.value?.trim(),
    llm_api_key: document.getElementById('set-llm_api_key')?.value?.trim(),
    llm_model: document.getElementById('set-llm_model')?.value?.trim(),
  };
}

async function refreshLlmModels({ quiet = false } = {}) {
  const { llm_base_url, llm_api_key } = llmFormValues();
  try {
    const data = await api.getLlmModels(llm_base_url, llm_api_key || undefined);
    populateModelDatalist(data.models || data.history || []);
    if (data.error && !quiet) {
      toast(data.error, 'err');
    } else if (!quiet && (data.discovered?.length || data.models?.length)) {
      toast(`Found ${(data.discovered || data.models).length} model(s)`, 'ok');
    }
  } catch (e) {
    if (!quiet) toast(e.message || 'Could not fetch models', 'err');
  }
}

async function testLlm() {
  if (!testBtn) return;
  const vals = llmFormValues();
  if (!vals.llm_base_url) {
    toast('Enter a base URL first', 'err');
    return;
  }
  if (!vals.llm_model) {
    toast('Enter or select a model id', 'err');
    return;
  }
  testBtn.disabled = true;
  if (llmTestStatus) llmTestStatus.textContent = 'Testing…';
  try {
    const r = await api.testLlmConnection(vals);
    if (r.ok) {
      const msg = `Connected (${r.latency_ms}ms) — ${r.sample || 'ok'}`;
      if (llmTestStatus) llmTestStatus.textContent = msg;
      toast(msg, 'ok');
    } else {
      const msg = r.error || 'Connection failed';
      if (llmTestStatus) llmTestStatus.textContent = msg;
      toast(msg, 'err');
    }
  } catch (e) {
    if (llmTestStatus) llmTestStatus.textContent = e.message;
    toast(e.message || 'Test failed', 'err');
  } finally {
    testBtn.disabled = false;
  }
}

function renderSettings() {
  if (!container || !state.settingsData) return;
  const order = [
    { id: 'models', title: 'Models', desc: 'Which local or connected models power chat and retrieval.', keys: SETTINGS_SECTIONS.models },
    { id: 'chunking', title: 'Chunking', desc: 'Applies to newly ingested documents.', keys: SETTINGS_SECTIONS.chunking },
    { id: 'retrieval', title: 'Retrieval', desc: 'Controls what gets pulled into context per query.', keys: SETTINGS_SECTIONS.retrieval },
  ];

  let html = '';
  if (state.settingsData.recommendations) {
    const r = state.settingsData.recommendations;
    html += `<div class="recommend-box"><strong>Local only</strong><br>
      LLM: ${esc(r.llm.provider)} — ${r.llm.models.slice(0, 2).join(', ')}<br>
      Embed: ${esc(r.embedding.recommended)}</div>`;
  }

  for (const group of order) {
    const sections = state.settingsData.sections.filter(s => group.keys.includes(s.id));
    html += `<div class="sgroup"><h2>${group.title}</h2><div class="desc">${group.desc}</div>`;
    for (const sec of sections) {
      html += sec.fields.map(fieldInput).join('');
      if (sec.id === 'llm') {
        html += `<div class="llm-actions">
          <button type="button" class="btn" id="llm-refresh-models">Refresh models</button>
          <button type="button" class="btn" id="llm-test-btn">Test connection</button>
          <span class="llm-test-status" id="llm-test-status"></span>
        </div>`;
      }
    }
    html += '</div>';
  }
  container.innerHTML = html;

  testBtn = document.getElementById('llm-test-btn');
  refreshModelsBtn = document.getElementById('llm-refresh-models');
  llmTestStatus = document.getElementById('llm-test-status');
  testBtn?.addEventListener('click', testLlm);
  refreshModelsBtn?.addEventListener('click', () => refreshLlmModels());

  container.querySelectorAll('.toggle').forEach(tog => {
    tog.addEventListener('click', () => tog.classList.toggle('on'));
  });
  container.querySelectorAll('input[type=range]').forEach(r => {
    r.addEventListener('input', () => {
      r.parentElement.querySelector('.rangeval').textContent = r.value;
    });
  });

  populateModelDatalist(state.settingsData.llm_model_history || []);
}

function collectSettings() {
  const updates = {};
  container?.querySelectorAll('[data-key]').forEach(el => {
    const key = el.dataset.key;
    if (el.dataset.type === 'bool') {
      updates[key] = el.classList.contains('on');
    } else if (el.type === 'number') {
      updates[key] = Number(el.value);
    } else {
      if (el.type === 'password' && !el.value) return;
      updates[key] = el.value;
    }
  });
  return updates;
}

function changedReindexFields() {
  if (!state.settingsSnapshot) return [];
  const updates = collectSettings();
  const changed = [];
  container?.querySelectorAll('.field[data-reindex="1"]').forEach(fieldEl => {
    const inp = fieldEl.querySelector('[data-key]');
    if (!inp) return;
    const key = inp.dataset.key;
    let val;
    if (inp.dataset.type === 'bool') val = String(inp.classList.contains('on'));
    else val = String(inp.type === 'number' ? Number(inp.value) : inp.value);
    if (val !== state.settingsSnapshot[key]) changed.push(key);
  });
  return changed;
}

function updateReindexBanner() {
  if (!reindexBanner) return;
  const changed = changedReindexFields();
  if (changed.length) {
    reindexBanner.classList.remove('hidden');
    reindexBanner.textContent = `${changed.length} setting${changed.length > 1 ? 's' : ''} changed — existing documents need re-indexing to apply.`;
  } else {
    reindexBanner.classList.add('hidden');
  }
}

async function saveSettings() {
  try {
    const d = await api.patchSettings(collectSettings());
    if (d.llm_test?.ok) {
      toast(`${d.message} LLM connected (${d.llm_test.latency_ms}ms).`, 'ok');
    } else if (d.llm_test && !d.llm_test.ok) {
      toast(d.message || 'Saved with LLM warning', 'err');
    } else {
      toast(d.message || 'Saved', 'ok');
    }
    await loadSettings();
    import('./chat.js').then(m => m.refreshScopeRow());
  } catch (e) {
    toast(e.message || 'Save failed', 'err');
  }
}

async function doReindex() {
  reindexBtn.disabled = true;
  reindexBtn.textContent = 'Starting…';
  const prog = document.getElementById('reindex-progress');
  const bar = document.getElementById('reindex-bar');
  const msg = document.getElementById('reindex-msg');
  try {
    const start = await api.reindexAll();
    if (!start.started && start.status === 'running') {
      toast('Re-index already running', 'err');
      return;
    }
    prog?.classList.remove('hidden');
    if (msg) msg.textContent = start.message || 'Re-indexing…';

    if (reindexStream) reindexStream.close();
    reindexStream = api.reindexStream((data) => {
      if (bar) bar.style.width = `${data.progress || 0}%`;
      if (msg) msg.textContent = data.message || data.current_file || '';
      if (data.status === 'done') {
        toast('Re-index complete', 'ok');
        reindexBanner?.classList.add('hidden');
        prog?.classList.add('hidden');
        import('./knowledge-base.js').then(m => m.loadFiles());
      } else if (data.status === 'error') {
        toast(data.error || 'Re-index failed', 'err');
        prog?.classList.add('hidden');
      }
    });
  } catch (e) {
    toast(e.message, 'err');
    prog?.classList.add('hidden');
  } finally {
    reindexBtn.disabled = false;
    reindexBtn.textContent = 'Re-index all';
  }
}

async function doRepairOrphans() {
  const btn = document.getElementById('repair-orphans-btn');
  if (btn) btn.disabled = true;
  try {
    const d = await api.repairOrphans();
    toast(d.message || 'Repair complete', d.failed?.length ? 'err' : 'ok');
  } catch (e) {
    toast(e.message || 'Repair failed', 'err');
  } finally {
    if (btn) btn.disabled = false;
  }
}
