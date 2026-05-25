import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


class FolderHandler(FileSystemEventHandler):
    def __init__(self, index, sync_fn):
        self.index = index
        self.sync_fn = sync_fn
        self._last_event = 0

    def on_created(self, event):
        if not event.is_directory:
            self._handle(event.src_path, "New file")

    def on_modified(self, event):
        if not event.is_directory:
            self._handle(event.src_path, "File changed")

    def _handle(self, path, label):
        # Debounce — ignore duplicate events within 2 seconds
        now = time.time()
        if now - self._last_event < 2:
            return
        self._last_event = now
        print(f"\n{label} detected: {path}")
        self.sync_fn(self.index)


def start_watcher(folder, index, sync_fn):
    handler = FolderHandler(index, sync_fn)
    observer = Observer()
    observer.schedule(handler, folder, recursive=True)
    observer.start()
    print(f"Watching {folder} for changes...")
    return observer