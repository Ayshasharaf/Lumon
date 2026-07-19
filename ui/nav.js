import { state, setPage } from './state.js';

export function navigate(page) {
  setPage(page);
  document.querySelectorAll('.page').forEach(p => {
    p.classList.toggle('active', p.id === `page-${page}`);
  });
  document.querySelectorAll('.rbtn[data-page]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.page === page);
  });
}

export function openKnowledgeDoc(name, chunkIndex = null) {
  state.kbPendingOpen = { name, chunkIndex };
  navigate('kb');
  import('./pages/knowledge-base.js').then(m => m.openDoc(name, chunkIndex));
}
