const API = window.location.origin;

async function parseJson(res) {
  const data = await res.json();
  if (!res.ok) {
    const detail = data.detail;
    const msg = typeof detail === 'string'
      ? detail
      : Array.isArray(detail)
        ? detail.map(d => d.msg || d).join(' · ')
        : detail?.errors?.join?.(' · ') || 'Request failed';
    throw new Error(msg);
  }
  return data;
}

export async function getHealth() {
  const res = await fetch(`${API}/health`);
  return res.json();
}

export async function getFiles() {
  return parseJson(await fetch(`${API}/files`));
}

export async function getCollections() {
  return parseJson(await fetch(`${API}/collections`));
}

export async function uploadFile(file, folder = '') {
  const fd = new FormData();
  fd.append('file', file);
  const url = folder
    ? `${API}/upload?folder=${encodeURIComponent(folder)}`
    : `${API}/upload`;
  return parseJson(await fetch(url, { method: 'POST', body: fd }));
}

export async function deleteFile(name) {
  return parseJson(await fetch(`${API}/files/${encodeURIComponent(name)}`, { method: 'DELETE' }));
}

export async function retryFile(name) {
  return parseJson(await fetch(`${API}/files/${encodeURIComponent(name)}/retry`, { method: 'POST' }));
}

export async function getFileChunks(name) {
  return parseJson(await fetch(`${API}/files/${encodeURIComponent(name)}/chunks`));
}

export async function getSettings() {
  return parseJson(await fetch(`${API}/settings`));
}

export async function patchSettings(settings) {
  return parseJson(await fetch(`${API}/settings`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ settings }),
  }));
}

export async function reindexAll() {
  return parseJson(await fetch(`${API}/settings/reindex`, { method: 'POST' }));
}

export function reindexStream(onEvent) {
  const es = new EventSource(`${API}/settings/reindex/stream`);
  es.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data);
      onEvent(data);
      if (data.status === 'done' || data.status === 'error') es.close();
    } catch { /* ignore */ }
  };
  es.onerror = () => es.close();
  return es;
}

export async function repairOrphans() {
  return parseJson(await fetch(`${API}/settings/repair-orphans`, { method: 'POST' }));
}

export async function getChatSessions(limit = 30) {
  return parseJson(await fetch(`${API}/chat/sessions?limit=${limit}`));
}

export async function getChat(sessionId) {
  return parseJson(await fetch(`${API}/chat/${sessionId}`));
}

export async function deleteChat(sessionId) {
  return parseJson(await fetch(`${API}/chat/${sessionId}`, { method: 'DELETE' }));
}

export async function exportChat(sessionId, format = 'md') {
  const res = await fetch(`${API}/chat/${sessionId}/export?format=${format}`);
  if (!res.ok) throw new Error('Export failed');
  return format === 'json' ? res.json() : res.text();
}

export async function ask(body, { enrich = false } = {}) {
  const params = new URLSearchParams();
  if (enrich) params.set('enrich', 'true');
  params.set('debug', 'true');
  return parseJson(await fetch(`${API}/ask?${params}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }));
}

export function askStream(body, { enrich = false } = {}) {
  const params = new URLSearchParams();
  if (enrich) params.set('enrich', 'true');
  params.set('debug', 'true');
  return fetch(`${API}/ask/stream?${params}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export async function getLlmModels(baseUrl, apiKey) {
  const params = new URLSearchParams();
  if (baseUrl) params.set('base_url', baseUrl);
  if (apiKey) params.set('api_key', apiKey);
  const qs = params.toString();
  return parseJson(await fetch(`${API}/settings/llm/models${qs ? `?${qs}` : ''}`));
}

export async function testLlmConnection({ llm_base_url, llm_api_key, llm_model } = {}) {
  return parseJson(await fetch(`${API}/settings/llm/test`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ llm_base_url, llm_api_key, llm_model }),
  }));
}
