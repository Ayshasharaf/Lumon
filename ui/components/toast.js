let toastEl;

export function initToast() {
  toastEl = document.getElementById('toast');
}

export function toast(msg, type = '') {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.className = `toast show ${type}`;
  setTimeout(() => { toastEl.className = 'toast'; }, 3000);
}
