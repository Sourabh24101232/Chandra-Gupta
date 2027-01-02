"use client";

import { useMemo, useState } from "react";
import {
  Database,
  FileText,
  PanelLeftClose,
  Plus,
  Search,
  Trash2,
  Wrench,
} from "lucide-react";
import type { HealthResponse, InspectorTab, ThreadSummary } from "@/lib/types";
import { Button } from "./ui/button";

function groupThreadsByDate(threads: ThreadSummary[]) {
  if (threads.length === 0) return [];
  const now = new Date();
  const startOfToday = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate(),
  ).getTime();
  const sevenDaysAgo = startOfToday - 7 * 24 * 60 * 60 * 1000;

  const today: ThreadSummary[] = [];
  const week: ThreadSummary[] = [];
  const older: ThreadSummary[] = [];

  for (const t of threads) {
    const ts = Date.parse(t.updated_at || "");
    if (!Number.isNaN(ts) && ts >= startOfToday) {
      today.push(t);
    } else if (!Number.isNaN(ts) && ts >= sevenDaysAgo) {
      week.push(t);
    } else {
      older.push(t);
    }
  }

  return [
    { label: "Today", items: today },
    { label: "Previous 7 days", items: week },
    { label: "Older", items: older },
  ].filter((g) => g.items.length > 0);
}

export function Sidebar({
  threads,
  activeThreadId,
  health,
  onNewThread,
  onSelectThread,
  onDeleteThread,
  onOpenInspector,
  onCollapse,
  onOpenPalette,
}: {
  threads: ThreadSummary[];
  activeThreadId: string;
  health: HealthResponse | null;
  onNewThread: () => void;
  onSelectThread: (threadId: string) => void;
  onDeleteThread: (threadId: string) => void;
  onOpenInspector: (tab: InspectorTab) => void;
  onCollapse?: () => void;
  onOpenPalette: () => void;
}) {
  const [query, setQuery] = useState("");

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? threads.filter((t) => t.title.toLowerCase().includes(q))
      : threads;
    return groupThreadsByDate(filtered);
  }, [threads, query]);

  const dbLabel =
    health?.persistence.backend === "postgres"
      ? "pg"
      : health?.persistence.backend === "sqlite"
        ? "sqlite"
        : "db";
  const dbOk = Boolean(health && !health.startup_error && !health.persistence.error);
  const connectedMcp =
    health?.mcp_servers.filter((s) => s.status === "connected").length ?? 0;

  return (
    <aside className="flex h-full w-full flex-col bg-[var(--rail)] text-[var(--ink)]">
      {/* Header */}
      <div className="flex h-12 shrink-0 items-center justify-between px-3">
        <span className="text-[14px] font-semibold tracking-[-0.02em] text-[var(--ink)]">
          Chandra-Gupta
        </span>
        <div className="flex items-center gap-0.5">
          {onCollapse ? (
            <Button
              variant="ghost"
              size="icon"
              onClick={onCollapse}
              aria-label="Collapse sidebar"
              title="Collapse sidebar"
            >
              <PanelLeftClose className="h-4 w-4" strokeWidth={1.6} />
            </Button>
          ) : null}
        </div>
      </div>

      {/* Primary action + Filter */}
      <div className="space-y-2 px-2.5 pb-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onNewThread}
            className="flex h-8 flex-1 items-center gap-2 rounded-[5px] border border-[var(--border)] bg-[var(--surface)] px-2.5 text-[13px] font-medium text-[var(--ink)] transition-colors duration-150 hover:border-[var(--border-strong)] hover:bg-[var(--hover)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] cursor-pointer"
          >
            <Plus className="h-3.5 w-3.5 text-[var(--accent)]" strokeWidth={2} />
            New thread
          </button>
          <button
            type="button"
            onClick={onOpenPalette}
            title="Quick switcher (Ctrl+K)"
            aria-label="Open quick switcher"
            className="flex h-8 items-center rounded-[5px] border border-[var(--border)] bg-[var(--surface)] px-2 font-mono text-[11px] text-[var(--ink-muted)] transition-colors duration-150 hover:border-[var(--border-strong)] hover:text-[var(--ink)] cursor-pointer"
          >
            ⌘K
          </button>
        </div>

        <div className="relative">
          <Search
            className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]"
            strokeWidth={1.6}
          />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter threads..."
            aria-label="Filter threads"
            className="h-7 w-full rounded-[5px] border border-transparent bg-[var(--surface-sunken)] pr-2 pl-8 text-[12.5px] text-[var(--ink)] placeholder:text-[var(--ink-muted)] transition-colors duration-150 focus:border-[var(--border-strong)] focus:bg-[var(--surface)] focus:outline-none"
          />
        </div>
      </div>

      {/* Thread history */}
      <nav
        aria-label="Conversation history"
        className="flex-1 overflow-y-auto px-2 py-1"
      >
        {groups.length === 0 ? (
          <p className="px-2 py-6 text-[12.5px] text-[var(--ink-muted)]">
            {query ? "No matching threads." : "No saved threads yet."}
          </p>
        ) : (
          groups.map((group) => (
            <div key={group.label} className="mb-3">
              <p className="px-2 pb-1 text-[11px] font-medium tracking-[0.02em] text-[var(--ink-muted)]">
                {group.label}
              </p>
              <ul className="space-y-0.5">
                {group.items.map((thread) => {
                  const isActive = thread.thread_id === activeThreadId;
                  return (
                    <li key={thread.thread_id} className="group relative">
                      <button
                        type="button"
                        onClick={() => onSelectThread(thread.thread_id)}
                        className={`flex w-full items-center rounded-[5px] py-1.5 pr-7 pl-2 text-left text-[13px] leading-[1.35] transition-colors duration-150 cursor-pointer ${
                          isActive
                            ? "bg-[var(--surface)] font-medium text-[var(--ink)] shadow-[0_1px_1px_rgba(0,0,0,0.03)]"
                            : "text-[var(--ink-secondary)] hover:bg-[var(--hover)] hover:text-[var(--ink)]"
                        }`}
                      >
                        {isActive ? (
                          <span
                            className="mr-2 h-3 w-[2px] shrink-0 rounded-full bg-[var(--accent)]"
                            aria-hidden="true"
                          />
                        ) : null}
                        <span className="truncate">{thread.title}</span>
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteThread(thread.thread_id);
                        }}
                        aria-label={`Delete ${thread.title}`}
                        title="Delete thread"
                        className="absolute top-1/2 right-1 -translate-y-1/2 rounded-[4px] p-1 text-[var(--ink-muted)] opacity-0 transition-opacity duration-150 hover:bg-[var(--status-error-bg)] hover:text-[var(--status-error)] focus-visible:opacity-100 group-hover:opacity-100 cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))
        )}
      </nav>

      {/* Bottom workspace switches & runtime status */}
      <div className="shrink-0 border-t border-[var(--border)] px-2 py-2">
        <div className="space-y-0.5">
          <button
            type="button"
            onClick={() => onOpenInspector("sources")}
            className="flex w-full items-center gap-2 rounded-[5px] px-2 py-1.5 text-[12.5px] text-[var(--ink-secondary)] transition-colors duration-150 hover:bg-[var(--hover)] hover:text-[var(--ink)] cursor-pointer"
          >
            <FileText className="h-3.5 w-3.5" strokeWidth={1.6} />
            Sources &amp; YouTube
          </button>
          <button
            type="button"
            onClick={() => onOpenInspector("memory")}
            className="flex w-full items-center gap-2 rounded-[5px] px-2 py-1.5 text-[12.5px] text-[var(--ink-secondary)] transition-colors duration-150 hover:bg-[var(--hover)] hover:text-[var(--ink)] cursor-pointer"
          >
            <Database className="h-3.5 w-3.5" strokeWidth={1.6} />
            Memory
          </button>
          <button
            type="button"
            onClick={() => onOpenInspector("tools")}
            className="flex w-full items-center gap-2 rounded-[5px] px-2 py-1.5 text-[12.5px] text-[var(--ink-secondary)] transition-colors duration-150 hover:bg-[var(--hover)] hover:text-[var(--ink)] cursor-pointer"
          >
            <Wrench className="h-3.5 w-3.5" strokeWidth={1.6} />
            Tools &amp; Runtime
          </button>
        </div>

        <div className="mt-2 flex items-center justify-between border-t border-[var(--border)] px-2 pt-2 font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                !health
                  ? "bg-[var(--ink-muted)]"
                  : dbOk
                    ? "bg-[var(--status-ok)]"
                    : "bg-[var(--status-warn)]"
              }`}
              aria-hidden="true"
            />
            {health ? `${dbLabel} · ${dbOk ? "ok" : "warn"}` : "connecting"}
          </span>
          <span>{health ? `mcp · ${connectedMcp}` : "mcp · —"}</span>
        </div>
      </div>
    </aside>
  );
}
