import * as api from '../api.js';
import { state } from '../state.js';
import { esc } from '../components/markdown.js';
import { toast } from '../components/toast.js';
import { askAboutFile } from '../actions.js';

let docTableBody, chunkDetail, searchEl, filterEl, uploadInput, kbSub;
let pollTimer = null;
let batchUploadCount = 0;
let batchUploadSettled = 0;

const STAGE_LABELS = {
  parsing: 'Parsing',
  chunking: 'Chunking',
  embedding: 'Embedding',
  writing: 'Writing',
};

export function initKnowledgeBase() {
  docTableBody = document.getElementById('doc-table-body');
  chunkDetail = document.getElementById('chunkdetail');
  searchEl = document.getElementById('kb-search');
  filterEl = document.getElementById('kb-collection');
  uploadInput = document.getElementById('kb-upload');
  kbSub = document.getElementById('kb-sub');

  document.getElementById('kb-upload-btn')?.addEventListener('click', () => uploadInput?.click());
  uploadInput?.addEventListener('change', e => handleUpload(e.target.files));
  filterEl?.addEventListener('change', () => renderDocTable());
  searchEl?.addEventListener('input', () => renderDocTable());

  const drop = document.getElementById('kb-drop');
  drop?.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('drag'); });
  drop?.addEventListener('dragleave', () => drop.classList.remove('drag'));
  drop?.addEventListener('drop', e => {
    e.preventDefault();
    drop.classList.remove('drag');
    handleUpload(e.dataTransfer.files);
  });
}

export async function loadFiles() {
  try {
    const [{ files = [] }, { collections = [] }] = await Promise.all([
      api.getFiles(),
      api.getCollections(),
    ]);
    state.allFiles = files;
    populateCollections(collections);
    renderDocTable();
    updateKbSub();
    managePolling(files);
    checkBatchComplete(files);
    if (state.kbPendingOpen) {
      const { name, chunkIndex } = state.kbPendingOpen;
      state.kbPendingOpen = null;
      await openDoc(name, chunkIndex);
    }
  } catch { /* ignore */ }
}

function populateCollections(collections) {
  if (!filterEl) return;
  const prev = filterEl.value;
  filterEl.innerHTML = '<option value="">All collections</option>' +
    collections.map(c => `<option value="${esc(c.name)}">${esc(c.name)} (${c.file_count})</option>`).join('');
  if (prev) filterEl.value = prev;
}

function updateKbSub() {
  if (!kbSub) return;
  const n = state.allFiles.length;
  const chunks = state.allFiles.reduce((a, f) => a + (f.chunk_count || 0), 0);
  kbSub.textContent = n
    ? `${n} document${n > 1 ? 's' : ''} · ${chunks} chunks`
    : 'No documents yet';
}

function isProcessing(f) {
  return ['queued', 'processing'].includes(f.status);
}

function managePolling(files) {
  const needsPoll = files.some(isProcessing);
  if (needsPoll && !pollTimer) {
    pollTimer = setInterval(loadFiles, 2000);
  } else if (!needsPoll && pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function fileIconExt(name) {
  return (name.split('.').pop() || '').toUpperCase().slice(0, 3);
}

function statusCell(f) {
  if (f.status === 'failed') {
    return `<span class="status-failed"><span class="sdot err"></span> failed
      <button type="button" class="retry-btn" data-name="${esc(f.name)}">Retry</button>
      <div class="fail-reason">${esc(f.failure_reason || 'Indexing failed')}</div></span>`;
  }
  if (isProcessing(f)) {
    const label = STAGE_LABELS[f.stage] || f.stage || 'Queued';
    return `<span class="status-proc"><span class="sdot pulse"></span> ${esc(label)}</span>`;
  }
  if (f.status === 'indexed' || !f.status) {
    return `<span class="badge ok">indexed</span>`;
  }
  return `<span class="badge">${esc(f.status)}</span>`;
}

function renderDocTable() {
  if (!docTableBody) return;
  const q = (searchEl?.value || '').toLowerCase();
  const filter = filterEl?.value || '';
  const visible = state.allFiles.filter(f => {
    if (filter && f.collection !== filter && !f.name.startsWith(filter + '/')) return false;
    if (q && !f.name.toLowerCase().includes(q)) return false;
    return true;
  });

  if (!visible.length) {
    docTableBody.innerHTML = `<tr><td colspan="4" class="kb-empty-cell">No documents yet. Upload files above.</td></tr>`;
    return;
  }

  docTableBody.innerHTML = visible.map(f => `
    <tr class="doc-row${state.selectedDoc === f.name ? ' active' : ''}" data-name="${esc(f.name)}">
      <td><div class="fname"><div class="ficon">${esc(fileIconExt(f.name))}</div>${esc(f.name.split('/').pop())}</div></td>
      <td class="badge">${f.chunk_count || '—'}</td>
      <td>${statusCell(f)}</td>
      <td><div class="kb-actions">
        <button type="button" class="kb-act" data-ask="${esc(f.name)}" title="Ask about this file">Ask</button>
        <button type="button" class="kb-act danger" data-del="${esc(f.name)}" title="Remove from index">Remove</button>
      </div></td>
    </tr>`).join('');

  docTableBody.querySelectorAll('.doc-row').forEach(row => {
    row.addEventListener('click', e => {
      if (e.target.closest('.retry-btn, .kb-act')) return;
      openDoc(row.dataset.name);
    });
  });
  docTableBody.querySelectorAll('[data-ask]').forEach(btn => {
    btn.addEventListener('click', e => {
      e.stopPropagation();
      if (btn.closest('tr')?.querySelector('.status-proc')) {
        toast('Wait until indexing finishes', 'err');
        return;
      }
      askAboutFile(btn.dataset.ask);
    });
  });
  docTableBody.querySelectorAll('[data-del]').forEach(btn => {
    btn.addEventListener('click', e => {
      e.stopPropagation();
      deleteDoc(btn.dataset.del);
    });
  });
  docTableBody.querySelectorAll('.retry-btn').forEach(btn => {
    btn.addEventListener('click', async e => {
      e.stopPropagation();
      try {
        const d = await api.retryFile(btn.dataset.name);
        toast(d.message || 'Queued for retry', 'ok');
        loadFiles();
      } catch (err) {
        toast(err.message, 'err');
      }
    });
  });
}

export async function openDoc(name, chunkIndex = null) {
  state.selectedDoc = name;
  renderDocTable();
  if (!chunkDetail) return;
  chunkDetail.innerHTML = '<div class="kb-empty">Loading chunks…</div>';
  try {
    const data = await api.getFileChunks(name);
    const file = state.allFiles.find(f => f.name === name);
    chunkDetail.innerHTML = `
      <div class="cd-hdr">
        <div class="name">${esc(name)}</div>
        <div class="meta">${data.child_count} chunks${file?.ocr_pages ? ` · OCR ${file.ocr_pages}p` : ''}</div>
      </div>
      ${data.children.length ? data.children.map(c => `
        <div class="chunkrow${chunkIndex === c.chunk_index ? ' cited' : ''}" id="chunk-${c.chunk_index}">
          <div class="chunkid">#${String(c.chunk_index).padStart(2, '0')}</div>
          <div class="chunktext">${esc(c.text)}</div>
          <div class="chunkmeta">${c.char_len} chars${chunkIndex === c.chunk_index ? '<br><span class="cited-tag">cited ↑</span>' : ''}</div>
        </div>`).join('') : '<div class="kb-empty">No chunks yet — wait for indexing.</div>'}`;

    if (chunkIndex != null) {
      const target = document.getElementById(`chunk-${chunkIndex}`);
      target?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  } catch {
    chunkDetail.innerHTML = '<div class="kb-empty">Could not load chunks.</div>';
    toast('Could not load chunks', 'err');
  }
}

async function handleUpload(fileList) {
  if (!fileList?.length) return;
  const folder = filterEl?.value || '';
  batchUploadCount = fileList.length;
  batchUploadSettled = 0;
  let failed = 0;

  for (const f of fileList) {
    try {
      await api.uploadFile(f, folder);
    } catch (e) {
      failed++;
      toast(e.message || `Failed: ${f.name}`, 'err');
    }
    batchUploadSettled++;
  }
  if (uploadInput) uploadInput.value = '';

  await loadFiles();
  const processing = state.allFiles.some(isProcessing);
  if (!processing) {
    if (failed === batchUploadCount) {
      toast('Upload failed', 'err');
    } else if (failed) {
      toast(`${batchUploadCount - failed} uploaded, ${failed} failed`, 'err');
    } else {
      toast(`${batchUploadCount} file${batchUploadCount > 1 ? 's' : ''} indexed`, 'ok');
    }
  } else {
    toast(`${batchUploadCount} file${batchUploadCount > 1 ? 's' : ''} queued for indexing`, 'ok');
  }
}

export function checkBatchComplete(files) {
  if (!batchUploadCount) return;
  const anyProc = files.some(isProcessing);
  if (!anyProc && batchUploadSettled >= batchUploadCount) {
    const failed = files.filter(f => f.status === 'failed').length;
    if (failed) toast(`${failed} file(s) failed indexing`, 'err');
    else toast('Indexing complete', 'ok');
    batchUploadCount = 0;
  }
}

export async function deleteDoc(name) {
  if (!confirm(`Remove "${name.split('/').pop()}" from the knowledge base?`)) return;
  try {
    const d = await api.deleteFile(name);
    if (state.selectedDoc === name) {
      state.selectedDoc = null;
      chunkDetail.innerHTML = '<div class="kb-empty">Select a document to view chunks.</div>';
    }
    toast(d.message, 'ok');
    loadFiles();
  } catch (e) {
    toast(e.message, 'err');
  }
}
