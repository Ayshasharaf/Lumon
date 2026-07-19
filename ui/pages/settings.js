import * as api from '../api.js';
import { state, SETTINGS_SECTIONS } from '../state.js';
import { esc } from '../components/markdown.js';
import { toast } from '../components/toast.js';

let container, reindexBanner, saveBtn, reindexBtn;

export function initSettings() {
  container = document.getElementById('settings-container');
  reindexBanner = document.getElementById('reindex-banner');
  saveBtn = document.getElementById('settings-save');
  reindexBtn = document.getElementById('reindex-btn');

  saveBtn?.addEventListener('click', saveSettings);
  reindexBtn?.addEventListener('click', doReindex);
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

function fieldInput(field) {
  const id = `set-${field.key}`;
  const hint = field.hint ? `<div class="hint">${esc(field.hint)}</div>` : '';
  const flag = field.requires_reindex ? '<div class="hint reindex-flag">Requires re-index</div>' : '';

  if (field.type === 'select') {
    const opts = (field.options || []).map(o => {
      const label = field.key === 'ocr_enabled' ? (o === 'true' ? 'On' : 'Off') : (o === '' ? 'Auto' : o);
      const cur = field.key === 'ocr_enabled' ? String(field.value) : String(field.value ?? '');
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
    }
    html += '</div>';
  }
  container.innerHTML = html;

  container.querySelectorAll('.toggle').forEach(tog => {
    tog.addEventListener('click', () => tog.classList.toggle('on'));
  });
  container.querySelectorAll('input[type=range]').forEach(r => {
    r.addEventListener('input', () => {
      r.parentElement.querySelector('.rangeval').textContent = r.value;
    });
  });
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
    toast(d.message || 'Saved', 'ok');
    await loadSettings();
    import('./chat.js').then(m => m.refreshScopeRow());
  } catch (e) {
    toast(e.message || 'Save failed', 'err');
  }
}

async function doReindex() {
  reindexBtn.disabled = true;
  reindexBtn.textContent = 'Re-indexing…';
  try {
    const d = await api.reindexAll();
    toast(d.message || 'Done', 'ok');
    reindexBanner?.classList.add('hidden');
    import('./knowledge-base.js').then(m => m.loadFiles());
  } catch (e) {
    toast(e.message, 'err');
  } finally {
    reindexBtn.disabled = false;
    reindexBtn.textContent = 'Re-index all';
  }
}

export function getSettingsValues() {
  return state.settingsData?.values;
}
