import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { fetchFsList } from "../api/fs";
import type { FsListResponse } from "../api/fs";
import { Button, IconButton } from "../ui/Button";
import { Select, TextInput } from "../ui/Controls";
import { Alert, EmptyState } from "../ui/Feedback";
import { PathDisplay } from "../ui/Layout";
import { Dialog } from "../ui/Dialog";
import { cx } from "../lib/cx";
import workflowStyles from "../patterns/Workflow.module.css";
import styles from "./ServerDirectoryPicker.module.css";

type CacheEntry<T> = { atMs: number; value: T };
const VISIBLE_ROWS = 10;
const FETCH_PAGE_SIZE = 200;
const MAX_BOOKMARKED_DIRS = 10;
const BOOKMARKS_STORAGE_KEY = "fastfib.picker.bookmarks.v1";
const BOOKMARKS_SYNC_EVENT = "fastfib:picker-bookmarks-updated";
let lastVisitedPickerPath: string | null = null;

type NavigateResult = { ok: true } | { ok: false; error: string; cancelled?: boolean };

function cacheKey(parts: Record<string, unknown>): string {
  const sorted = Object.fromEntries(Object.entries(parts).sort(([a], [b]) => a.localeCompare(b)));
  return JSON.stringify(sorted);
}

function formatMtime(ms: number | null): string {
  if (!ms) return "—";
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString();
}

function sanitizeBookmarkedPath(raw: string): string | null {
  const path = raw.trim();
  if (!path.startsWith("/")) return null;
  if (path.includes("\x00")) return null;
  return path;
}

function normalizeBookmarkedDirs(paths: readonly string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const rawPath of paths) {
    const safePath = sanitizeBookmarkedPath(rawPath);
    if (!safePath || seen.has(safePath)) continue;
    seen.add(safePath);
    out.push(safePath);
    if (out.length >= MAX_BOOKMARKED_DIRS) break;
  }
  return out;
}

function readStoredBookmarkedDirs(): string[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(BOOKMARKS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return normalizeBookmarkedDirs(parsed.filter((v): v is string => typeof v === "string"));
  } catch (error) {
    console.warn("[FastFIB] Unable to read bookmarked directories from localStorage:", error);
    return [];
  }
}

function writeStoredBookmarkedDirs(paths: readonly string[]) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(BOOKMARKS_STORAGE_KEY, JSON.stringify(paths));
  } catch (error) {
    console.warn("[FastFIB] Unable to persist bookmarked directories to localStorage:", error);
  }
}

function StarIcon({ filled }: { filled: boolean }) {
  return (
    <svg viewBox="0 0 24 24" width="14" height="14" role="img" aria-hidden="true" focusable="false">
      <path
        d="M12 2.6L14.7 8l5.9.9-4.3 4.2 1 5.9-5.3-2.8-5.3 2.8 1-5.9-4.3-4.2L9.3 8 12 2.6Z"
        fill={filled ? "currentColor" : "none"}
        stroke={filled ? "none" : "currentColor"}
        strokeWidth="1.9"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export default function ServerDirectoryPicker({
  open,
  title,
  initialPath,
  selectionMode = "directory",
  onClose,
  onSelect,
}: {
  open: boolean;
  title?: string;
  initialPath?: string | null;
  selectionMode?: "directory" | "file";
  onClose: () => void;
  onSelect: (path: string) => void;
}) {
  const listCache = useRef<Map<string, CacheEntry<FsListResponse>>>(new Map());
  const cacheTtlMs = 2000;

  const resolveInitialPath = useCallback((nextInitialPath: string | null | undefined) => {
    return nextInitialPath ?? lastVisitedPickerPath ?? "/";
  }, []);

  const [path, setPath] = useState<string>(() => resolveInitialPath(initialPath));
  const [pathInput, setPathInput] = useState<string>(() => resolveInitialPath(initialPath));
  const [sort, setSort] = useState<"name" | "mtime">("name");
  const [order, setOrder] = useState<"asc" | "desc">("asc");

  const [listState, setListState] = useState<{
    loading: boolean;
    error: string | null;
    data: FsListResponse | null;
    items: FsListResponse["items"];
  }>({ loading: false, error: null, data: null, items: [] });

  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [bookmarkedDirs, setBookmarkedDirs] = useState<string[]>(() => readStoredBookmarkedDirs());
  const [bookmarksOpen, setBookmarksOpen] = useState(false);
  // A bookmark that could not be opened; it is kept, with an offer to remove it.
  const [failedBookmark, setFailedBookmark] = useState<string | null>(null);

  const loadedPagesRef = useRef<Set<number>>(new Set());
  const loadMoreRef = useRef<{
    inFlight: boolean;
    requestedAtMs: number;
  }>({ inFlight: false, requestedAtMs: 0 });
  const requestGenerationRef = useRef(0);
  const navigateAbortRef = useRef<AbortController | null>(null);
  const loadMoreAbortRef = useRef<AbortController | null>(null);
  const effectAbortRef = useRef<AbortController | null>(null);
  const bookmarkMenuRef = useRef<HTMLDivElement | null>(null);

  const commitBookmarkedDirs = useCallback((updater: (prev: string[]) => string[]) => {
    setBookmarkedDirs((prev) => {
      const next = normalizeBookmarkedDirs(updater([...prev]));
      writeStoredBookmarkedDirs(next);
      window.dispatchEvent(new CustomEvent<string[]>(BOOKMARKS_SYNC_EVENT, { detail: next }));
      return next;
    });
  }, []);

  useEffect(() => {
    if (!open) return;
    const next = resolveInitialPath(initialPath);
    setPath(next);
    setPathInput(next);
    setSelectedPath(null);
  }, [open, initialPath, resolveInitialPath]);

  useEffect(() => {
    if (!open) return;
    lastVisitedPickerPath = path;
  }, [open, path]);

  useEffect(() => {
    if (!open) return;
    setSelectedPath(null);
  }, [open, path]);

  useEffect(() => {
    if (!open) {
      requestGenerationRef.current += 1;
      navigateAbortRef.current?.abort();
      navigateAbortRef.current = null;
      loadMoreAbortRef.current?.abort();
      loadMoreAbortRef.current = null;
      effectAbortRef.current?.abort();
      effectAbortRef.current = null;
      loadMoreRef.current.inFlight = false;
      setBookmarksOpen(false);
      setFailedBookmark(null);
      return;
    }
    setFailedBookmark(null);
    setBookmarkedDirs(readStoredBookmarkedDirs());
  }, [open]);

  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key !== BOOKMARKS_STORAGE_KEY) return;
      setBookmarkedDirs(readStoredBookmarkedDirs());
    };
    const onInternalSync = (event: Event) => {
      const detail = (event as CustomEvent<string[]>).detail;
      if (!Array.isArray(detail)) return;
      setBookmarkedDirs(normalizeBookmarkedDirs(detail));
    };
    window.addEventListener("storage", onStorage);
    window.addEventListener(BOOKMARKS_SYNC_EVENT, onInternalSync);
    return () => {
      window.removeEventListener("storage", onStorage);
      window.removeEventListener(BOOKMARKS_SYNC_EVENT, onInternalSync);
    };
  }, []);

  useEffect(() => {
    if (!bookmarksOpen) return;
    const onMouseDown = (event: MouseEvent) => {
      const root = bookmarkMenuRef.current;
      if (!root) return;
      if (event.target instanceof Node && root.contains(event.target)) return;
      setBookmarksOpen(false);
    };
    window.addEventListener("mousedown", onMouseDown);
    return () => window.removeEventListener("mousedown", onMouseDown);
  }, [bookmarksOpen]);

  const dirsOnly = selectionMode === "directory";
  const queryKeyBase = useMemo(() => {
    return cacheKey({ path, sort, order, includeHidden: false, dirsOnly });
  }, [path, sort, order, dirsOnly]);
  const queryKeyBaseRef = useRef(queryKeyBase);
  queryKeyBaseRef.current = queryKeyBase;

  const resetAndLoadFirstPage = useMemo(() => {
    return () => {
      loadedPagesRef.current = new Set();
      loadMoreRef.current = { inFlight: false, requestedAtMs: 0 };
      setListState({ loading: true, error: null, data: null, items: [] });
    };
  }, []);

  const navigateTo = useCallback(
    async (raw: string): Promise<NavigateResult> => {
      setFailedBookmark(null);
      const target = raw.trim();
      if (!target.startsWith("/")) {
        const message = "Path must be absolute.";
        setListState((prev) => ({ ...prev, loading: false, error: message }));
        return { ok: false, error: message };
      }
      if (target.includes("\x00")) {
        const message = "Invalid path.";
        setListState((prev) => ({ ...prev, loading: false, error: message }));
        return { ok: false, error: message };
      }

      requestGenerationRef.current += 1;
      const generation = requestGenerationRef.current;
      navigateAbortRef.current?.abort();
      loadMoreAbortRef.current?.abort();
      loadMoreAbortRef.current = null;
      effectAbortRef.current?.abort();
      effectAbortRef.current = null;
      loadMoreRef.current.inFlight = false;

      const controller = new AbortController();
      navigateAbortRef.current = controller;

      setListState((prev) => ({ ...prev, loading: true, error: null }));
      const page = 1;

      try {
        const data = await fetchFsList(
          {
            path: target,
            page,
            pageSize: FETCH_PAGE_SIZE,
            sort,
            order,
            includeHidden: false,
            dirsOnly,
          },
          controller.signal,
        );
        if (controller.signal.aborted || generation !== requestGenerationRef.current) {
          return { ok: false, error: "Cancelled", cancelled: true };
        }
        const canonicalKeyBase = cacheKey({ path: data.path, sort, order, includeHidden: false, dirsOnly });
        const canonicalQueryKey = cacheKey({ base: canonicalKeyBase, page, pageSize: FETCH_PAGE_SIZE });
        listCache.current.set(canonicalQueryKey, { atMs: Date.now(), value: data });
        loadedPagesRef.current = new Set([1]);
        loadMoreRef.current = { inFlight: false, requestedAtMs: 0 };
        setPath(data.path);
        setPathInput(data.path);
        setSelectedPath(null);
        setListState({ loading: false, error: null, data, items: data.items });
        return { ok: true };
      } catch (error) {
        if (controller.signal.aborted || generation !== requestGenerationRef.current) {
          return { ok: false, error: "Cancelled", cancelled: true };
        }
        const message = error instanceof Error ? error.message : "Unknown error";
        setListState((prev) => ({ ...prev, loading: false, error: message }));
        return { ok: false, error: message };
      } finally {
        if (navigateAbortRef.current === controller) {
          navigateAbortRef.current = null;
        }
      }
    },
    [dirsOnly, order, sort],
  );

  useEffect(() => {
    if (!open) return;
    if (!queryKeyBase) return;

    requestGenerationRef.current += 1;
    const generation = requestGenerationRef.current;
    navigateAbortRef.current?.abort();
    navigateAbortRef.current = null;
    loadMoreAbortRef.current?.abort();
    loadMoreAbortRef.current = null;
    effectAbortRef.current?.abort();
    loadMoreRef.current.inFlight = false;

    const controller = new AbortController();
    effectAbortRef.current = controller;
    const page = 1;
    const queryKey = cacheKey({ base: queryKeyBase, page, pageSize: FETCH_PAGE_SIZE });

    const now = Date.now();
    const cached = listCache.current.get(queryKey);
    if (cached && now - cached.atMs < cacheTtlMs) {
      loadedPagesRef.current.add(page);
      setListState({ loading: false, error: null, data: cached.value, items: cached.value.items });
      return () => {
        controller.abort();
        if (effectAbortRef.current === controller) effectAbortRef.current = null;
      };
    }

    resetAndLoadFirstPage();

    void (async () => {
      try {
        const data = await fetchFsList(
          { path, page, pageSize: FETCH_PAGE_SIZE, sort, order, includeHidden: false, dirsOnly },
          controller.signal,
        );
        if (controller.signal.aborted || generation !== requestGenerationRef.current) return;
        const canonicalKeyBase = cacheKey({ path: data.path, sort, order, includeHidden: false, dirsOnly });
        const canonicalQueryKey = cacheKey({ base: canonicalKeyBase, page, pageSize: FETCH_PAGE_SIZE });
        listCache.current.set(canonicalQueryKey, { atMs: Date.now(), value: data });
        if (data.path !== path) {
          setPath(data.path);
          setPathInput(data.path);
        }
        loadedPagesRef.current.add(page);
        setListState({ loading: false, error: null, data, items: data.items });
      } catch (error) {
        if (controller.signal.aborted || generation !== requestGenerationRef.current) return;
        const message = error instanceof Error ? error.message : "Unknown error";
        setListState({ loading: false, error: message, data: null, items: [] });
      }
    })();

    return () => {
      controller.abort();
      if (effectAbortRef.current === controller) effectAbortRef.current = null;
      loadMoreAbortRef.current?.abort();
      loadMoreAbortRef.current = null;
      loadMoreRef.current.inFlight = false;
    };
  }, [open, path, sort, order, dirsOnly, queryKeyBase, resetAndLoadFirstPage, cacheTtlMs]);

  const canLoadMore = useMemo(() => {
    const total = listState.data?.total ?? 0;
    return listState.items.length < total;
  }, [listState.data, listState.items.length]);

  const loadNextPage = useMemo(() => {
    return async () => {
      if (!open) return;
      if (!queryKeyBase) return;
      if (!listState.data) return;
      if (!canLoadMore) return;
      if (loadMoreRef.current.inFlight) return;

      const nextPage = Math.floor(listState.items.length / FETCH_PAGE_SIZE) + 1;
      if (loadedPagesRef.current.has(nextPage)) return;

      const expectedKeyBase = queryKeyBase;
      const generation = requestGenerationRef.current;
      loadMoreAbortRef.current?.abort();
      const controller = new AbortController();
      loadMoreAbortRef.current = controller;
      loadMoreRef.current.inFlight = true;
      loadMoreRef.current.requestedAtMs = Date.now();

      const queryKey = cacheKey({ base: queryKeyBase, page: nextPage, pageSize: FETCH_PAGE_SIZE });

      try {
        const now = Date.now();
        const cached = listCache.current.get(queryKey);
        const data =
          cached && now - cached.atMs < cacheTtlMs
            ? cached.value
            : await fetchFsList(
                {
                  path,
                  page: nextPage,
                  pageSize: FETCH_PAGE_SIZE,
                  sort,
                  order,
                  includeHidden: false,
                  dirsOnly,
                },
                controller.signal,
              );

        if (
          controller.signal.aborted ||
          generation !== requestGenerationRef.current ||
          queryKeyBaseRef.current !== expectedKeyBase
        ) {
          return;
        }
        listCache.current.set(queryKey, { atMs: Date.now(), value: data });
        loadedPagesRef.current.add(nextPage);
        setListState((prev) => ({
          loading: false,
          error: null,
          data,
          items: [...prev.items, ...data.items],
        }));
      } catch (error) {
        if (
          controller.signal.aborted ||
          generation !== requestGenerationRef.current ||
          queryKeyBaseRef.current !== expectedKeyBase
        ) {
          return;
        }
        const message = error instanceof Error ? error.message : "Unknown error";
        setListState((prev) => ({ ...prev, loading: false, error: message }));
      } finally {
        if (loadMoreAbortRef.current === controller) {
          loadMoreAbortRef.current = null;
          loadMoreRef.current.inFlight = false;
        }
      }
    };
  }, [open, path, sort, order, dirsOnly, queryKeyBase, listState.data, listState.items.length, canLoadMore]);

  const currentPath = listState.data?.path ?? path ?? "";
  const currentBookmarkPath = sanitizeBookmarkedPath(currentPath);
  const bookmarkTargetPath = currentBookmarkPath ?? sanitizeBookmarkedPath(pathInput);
  const isCurrentBookmarked = Boolean(bookmarkTargetPath && bookmarkedDirs.includes(bookmarkTargetPath));
  const showEmptyRow = Boolean(
    listState.data && !listState.loading && !listState.error && listState.items.length === 0,
  );
  const placeholderCount = Math.max(
    0,
    VISIBLE_ROWS - Math.min(VISIBLE_ROWS, showEmptyRow ? 1 : listState.items.length),
  );
  const placeholders = useMemo(() => Array.from({ length: placeholderCount }), [placeholderCount]);

  const navigateToBookmarkedDir = useCallback(
    async (bookmarkedPath: string) => {
      // A failure is shown in the listing; the bookmark stays until it is removed by hand.
      const result = await navigateTo(bookmarkedPath);
      if (!result.ok && result.cancelled) return;
      setBookmarksOpen(false);
      setFailedBookmark(result.ok ? null : bookmarkedPath);
    },
    [navigateTo],
  );

  useEffect(() => {
    if (!open) return;
    setBookmarksOpen(false);
  }, [open, currentPath]);

  // Opening an entry (double-click, or Enter on it): go into a folder, or choose a file.
  const openEntry = (item: { path: string; isDir: boolean }) => {
    if (item.isDir) void navigateTo(item.path);
    else if (selectionMode === "file") onSelect(item.path);
  };

  return (
    <Dialog
      open={open}
      title={title ?? (selectionMode === "file" ? "Choose a file" : "Choose a directory")}
      onClose={onClose}
      size="wide"
      className={styles.dialog}
      bodyClassName={styles.body}
      footer={
        <div className={styles.footer}>
          <div className={styles.footerPath}>
            <span className={styles.footerLabel}>Selected</span>
            <PathDisplay value={selectedPath} emptyLabel="—" className={styles.selectedPath} />
          </div>
          <div className={styles.footerActions}>
            <Button variant="secondary" onClick={onClose}>
              Cancel
            </Button>
            <Button
              variant="primary"
              disabled={!selectedPath}
              onClick={() => {
                if (selectedPath) onSelect(selectedPath);
              }}
            >
              {selectionMode === "file" ? "Use this file" : "Use this directory"}
            </Button>
          </div>
        </div>
      }
    >
      <div className={styles.toolbar}>
        <div className={styles.toolbarLeft}>
          <IconButton
            label="Parent directory"
            variant="secondary"
            disabled={!listState.data?.parentPath}
            onClick={() => {
              const parent = listState.data?.parentPath;
              if (!parent) return;
              void navigateTo(parent);
            }}
          >
            ↑
          </IconButton>
          <form
            className={styles.pathForm}
            onSubmit={(e) => {
              e.preventDefault();
              void navigateTo(pathInput);
            }}
          >
            <div className={styles.pathWrap} ref={bookmarkMenuRef}>
              <TextInput
                className={styles.pathInput}
                value={pathInput}
                onChange={(e) => setPathInput(e.target.value)}
                spellCheck={false}
                inputMode="text"
                aria-label="Current directory"
                title={currentPath || ""}
                placeholder="/path/to/directory"
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    e.preventDefault();
                    e.stopPropagation();
                    setPathInput(currentPath || "/");
                  }
                }}
              />
              <IconButton
                label="Bookmarked directories"
                variant="quiet"
                size="compact"
                className={styles.bookmarkMenuButton}
                aria-haspopup="menu"
                aria-expanded={bookmarksOpen}
                onClick={() => setBookmarksOpen((prev) => !prev)}
              >
                ▾
              </IconButton>
              {bookmarksOpen ? (
                <div className={styles.bookmarkMenu} role="menu" aria-label="Bookmarked directories">
                  {bookmarkedDirs.map((bookmarkedPath) => (
                    <Button
                      key={bookmarkedPath}
                      role="menuitem"
                      variant="quiet"
                      size="compact"
                      className={cx(
                        styles.bookmarkItem,
                        bookmarkedPath === currentBookmarkPath && styles.bookmarkCurrent,
                      )}
                      title={bookmarkedPath}
                      onClick={() => {
                        void navigateToBookmarkedDir(bookmarkedPath);
                      }}
                    >
                      {bookmarkedPath}
                    </Button>
                  ))}
                  <Button
                    role="menuitem"
                    variant="quiet"
                    size="compact"
                    className={cx(styles.bookmarkItem, styles.bookmarkClear)}
                    title="Clear bookmarked directories"
                    onClick={() => {
                      commitBookmarkedDirs(() => []);
                      setBookmarksOpen(false);
                    }}
                  >
                    Clear bookmarks
                  </Button>
                </div>
              ) : null}
            </div>
          </form>
        </div>

        <IconButton
          label={isCurrentBookmarked ? "Remove directory bookmark" : "Bookmark current directory"}
          variant="secondary"
          className={isCurrentBookmarked ? styles.bookmarkActive : undefined}
          aria-pressed={isCurrentBookmarked}
          title={isCurrentBookmarked ? "Remove from Bookmarks" : "Add to Bookmarks"}
          disabled={!bookmarkTargetPath}
          onClick={() => {
            if (!bookmarkTargetPath) return;
            commitBookmarkedDirs((prev) => {
              if (prev.includes(bookmarkTargetPath)) {
                return prev.filter((entry) => entry !== bookmarkTargetPath);
              }
              return [bookmarkTargetPath, ...prev].slice(0, MAX_BOOKMARKED_DIRS);
            });
          }}
        >
          <StarIcon filled={isCurrentBookmarked} />
        </IconButton>

        <div className={styles.toolbarRight}>
          <div className={styles.sortLabel}>Sort by</div>
          <Select
            compact
            className={styles.sortSelect}
            value={sort}
            onChange={(e) => setSort(e.target.value as "name" | "mtime")}
            aria-label="Sort by"
            title="Choose how entries are sorted."
          >
            <option value="name">Name</option>
            <option value="mtime">Modified</option>
          </Select>
          <IconButton
            label={order === "asc" ? "Sort descending" : "Sort ascending"}
            variant="secondary"
            size="compact"
            onClick={() => setOrder((prev) => (prev === "asc" ? "desc" : "asc"))}
          >
            {order === "asc" ? "↑" : "↓"}
          </IconButton>
        </div>
      </div>

      {listState.error ? (
        <Alert tone="danger" role="alert">
          <div className={workflowStyles.alertWithAction}>
            <span>{listState.error}</span>
            {failedBookmark && bookmarkedDirs.includes(failedBookmark) ? (
              <Button
                variant="secondary"
                size="compact"
                onClick={() => {
                  commitBookmarkedDirs((prev) => prev.filter((entry) => entry !== failedBookmark));
                  setFailedBookmark(null);
                }}
              >
                Remove bookmark
              </Button>
            ) : null}
          </div>
        </Alert>
      ) : null}

      {listState.data ? (
        <>
          <div
            className={styles.table}
            role="table"
            aria-label={selectionMode === "file" ? "Files and directories" : "Directories"}
            onScroll={(e) => {
              if (listState.loading) return;
              if (!canLoadMore) return;
              const el = e.currentTarget;
              const thresholdPx = 60;
              if (el.scrollTop + el.clientHeight >= el.scrollHeight - thresholdPx) {
                void loadNextPage();
              }
            }}
          >
            <div className={styles.tableHeader} role="row">
              <div className={styles.columnHeader} role="columnheader">
                Name
              </div>
              <div className={cx(styles.columnHeader, styles.modified)} role="columnheader">
                Modified
              </div>
            </div>
            {showEmptyRow ? (
              <div className={cx(styles.row, styles.placeholder)} role="row">
                <div className={styles.cell} role="cell">
                  <EmptyState>{selectionMode === "file" ? "No files or directories" : "No directories"}</EmptyState>
                </div>
                <div className={cx(styles.cell, styles.modified)} role="cell" />
              </div>
            ) : null}

            {listState.items.map((item) => (
              <div key={item.path} className={cx(styles.row, item.path === selectedPath && styles.selected)} role="row">
                <div className={styles.cell} role="cell">
                  <Button
                    variant="quiet"
                    size="compact"
                    className={styles.entry}
                    onClick={() => {
                      if (selectionMode === "directory" || !item.isDir) {
                        setSelectedPath(item.path);
                      } else {
                        setSelectedPath(null);
                      }
                    }}
                    onDoubleClick={() => openEntry(item)}
                    onKeyDown={(event) => {
                      // Enter opens, as a double-click does; Space selects, as a click does.
                      if (event.key === "Enter") {
                        event.preventDefault();
                        openEntry(item);
                      }
                    }}
                  >
                    {item.name}
                    {item.isDir ? "/" : ""}
                    {item.isSymlink ? <span className={styles.symlink}> ↪</span> : null}
                  </Button>
                </div>
                <div className={cx(styles.cell, styles.modified)} role="cell">
                  {formatMtime(item.mtimeMs)}
                </div>
              </div>
            ))}
            {placeholders.map((_, idx) => (
              <div
                key={`placeholder-${idx}`}
                className={cx(styles.row, styles.placeholder)}
                role="row"
                aria-hidden="true"
              >
                <div className={styles.cell} role="cell" />
                <div className={cx(styles.cell, styles.modified)} role="cell" />
              </div>
            ))}
          </div>
        </>
      ) : null}
    </Dialog>
  );
}
