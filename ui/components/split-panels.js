const PREFIX = 'lumon_panel_';

function readNum(key, fallback) {
  try {
    const v = localStorage.getItem(PREFIX + key);
    const n = v != null ? parseInt(v, 10) : NaN;
    return Number.isFinite(n) ? n : fallback;
  } catch {
    return fallback;
  }
}

function writeNum(key, n) {
  try {
    localStorage.setItem(PREFIX + key, String(Math.round(n)));
  } catch { /* private mode / blocked storage */ }
}

function readBool(key, fallback = false) {
  try {
    const v = localStorage.getItem(PREFIX + key);
    if (v == null) return fallback;
    return v === '1';
  } catch {
    return fallback;
  }
}

function writeBool(key, on) {
  try {
    localStorage.setItem(PREFIX + key, on ? '1' : '0');
  } catch { /* ignore */ }
}

const noopCtrl = {
  setOpen() {},
  toggle() {},
  isOpen: () => false,
};

/** Vertical split: drag handle resizes the adjacent panel. side='right' inverts drag for right panels. */
export function bindWidthResizer(handle, panel, {
  storageKey,
  min = 140,
  max = 520,
  defaultWidth = 200,
  side = 'left',
} = {}) {
  if (!handle || !panel) return;

  const apply = w => {
    const clamped = Math.min(max, Math.max(min, w));
    panel.style.width = `${clamped}px`;
    panel.style.flexShrink = '0';
    return clamped;
  };

  apply(readNum(storageKey, defaultWidth));

  let startX = 0;
  let startW = 0;

  const onMove = e => {
    const dx = e.clientX - startX;
    const delta = side === 'right' ? -dx : dx;
    const next = apply(startW + delta);
    writeNum(storageKey, next);
  };

  const onUp = () => {
    document.body.classList.remove('resizing');
    document.removeEventListener('mousemove', onMove);
    document.removeEventListener('mouseup', onUp);
  };

  handle.addEventListener('mousedown', e => {
    if (panel.classList.contains('collapsed')) return;
    e.preventDefault();
    startX = e.clientX;
    startW = panel.getBoundingClientRect().width;
    document.body.classList.add('resizing');
    document.addEventListener('mousemove', onMove);
    document.addEventListener('mouseup', onUp);
  });
}

/** Collapsible side panel — header button toggles open/closed. */
export function bindCollapsible(panel, {
  storageKey,
  toggleBtn,
  collapsedClass = 'collapsed',
  defaultOpen = true,
} = {}) {
  if (!panel) return noopCtrl;

  const setOpen = (open, save = true) => {
    panel.classList.toggle(collapsedClass, !open);
    if (toggleBtn) {
      toggleBtn.classList.toggle('is-open', open);
      toggleBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      toggleBtn.title = open ? (toggleBtn.dataset.closeTitle || 'Collapse panel') : (toggleBtn.dataset.openTitle || 'Expand panel');
    }
    if (save) writeBool(storageKey, open);
    panel.dispatchEvent(new CustomEvent('paneltoggle', { detail: { open } }));
  };

  setOpen(readBool(storageKey, defaultOpen), false);

  const toggle = () => setOpen(panel.classList.contains(collapsedClass));

  toggleBtn?.addEventListener('click', e => {
    e.preventDefault();
    e.stopPropagation();
    toggle();
  });

  return { setOpen, toggle, isOpen: () => !panel.classList.contains(collapsedClass) };
}

/** Init chat layout: sessions | chat | sources */
export function initChatPanels() {
  const sessions = document.getElementById('sessions-panel');
  const trace = document.getElementById('trace-panel');
  const sessHandle = document.getElementById('resize-sessions');
  const traceHandle = document.getElementById('resize-trace');

  if (!sessions || !trace) return noopCtrl;

  bindWidthResizer(sessHandle, sessions, {
    storageKey: 'chat_sessions_w',
    min: 160,
    max: 400,
    defaultWidth: 200,
    side: 'left',
  });

  bindWidthResizer(traceHandle, trace, {
    storageKey: 'chat_trace_w',
    min: 200,
    max: 480,
    defaultWidth: 280,
    side: 'right',
  });

  const traceCtrl = bindCollapsible(trace, {
    storageKey: 'chat_trace_open',
    toggleBtn: document.getElementById('trace-collapse'),
    defaultOpen: false,
  }) || noopCtrl;

  const sessionsCtrl = bindCollapsible(sessions, {
    storageKey: 'chat_sessions_open',
    toggleBtn: document.getElementById('sessions-collapse'),
    defaultOpen: true,
  }) || noopCtrl;

  const syncHandles = () => {
    sessHandle?.classList.toggle('hidden', sessions.classList.contains('collapsed'));
    traceHandle?.classList.toggle('hidden', trace.classList.contains('collapsed'));
  };
  sessions.addEventListener('paneltoggle', syncHandles);
  trace.addEventListener('paneltoggle', syncHandles);
  syncHandles();

  return { ...traceCtrl, sessions: sessionsCtrl };
}

/** Init KB doc list | chunk detail split */
export function initKbPanels() {
  const doclist = document.getElementById('kb-doclist');
  const handle = document.getElementById('resize-kb');
  bindWidthResizer(handle, doclist, {
    storageKey: 'kb_doclist_w',
    min: 240,
    max: 640,
    defaultWidth: 360,
    side: 'left',
  });
}
