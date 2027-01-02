"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Database,
  FileText,
  MessageSquare,
  Moon,
  Plus,
  Search,
  Sun,
  Wrench,
  X,
} from "lucide-react";
import type { InspectorTab, ThreadSummary } from "@/lib/types";

interface PaletteItem {
  id: string;
  group: string;
  label: string;
  hint?: string;
  icon: "new" | "thread" | "sources" | "memory" | "tools" | "theme";
  onSelect: () => void;
}

export function CommandPalette({
  open,
  threads,
  isDark,
  onClose,
  onNewThread,
  onSelectThread,
  onOpenInspector,
  onToggleTheme,
}: {
  open: boolean;
  threads: ThreadSummary[];
  isDark: boolean;
  onClose: () => void;
  onNewThread: () => void;
  onSelectThread: (threadId: string) => void;
  onOpenInspector: (tab: InspectorTab) => void;
  onToggleTheme: () => void;
}) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);

  // Sync open prop with native modal <dialog> API.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      if (!dialog.open) dialog.showModal();
      requestAnimationFrame(() => inputRef.current?.focus());
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Fallback light-dismiss for browsers without <dialog closedby="any">.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if ("closedBy" in HTMLDialogElement.prototype) return;

    const onClick = (event: MouseEvent) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) dialog.close();
    };
    dialog.addEventListener("click", onClick);
    return () => dialog.removeEventListener("click", onClick);
  }, []);

  const items = useMemo<PaletteItem[]>(() => {
    const base: PaletteItem[] = [
      {
        id: "action-new",
        group: "Actions",
        label: "Start new thread",
        hint: "New",
        icon: "new",
        onSelect: onNewThread,
      },
      {
        id: "action-sources",
        group: "Panels",
        label: "Open Sources & YouTube Notes",
        icon: "sources",
        onSelect: () => onOpenInspector("sources"),
      },
      {
        id: "action-memory",
        group: "Panels",
        label: "Open Memory Manager",
        icon: "memory",
        onSelect: () => onOpenInspector("memory"),
      },
      {
        id: "action-tools",
        group: "Panels",
        label: "Open Tools & Runtime",
        icon: "tools",
        onSelect: () => onOpenInspector("tools"),
      },
      {
        id: "action-theme",
        group: "Preferences",
        label: isDark ? "Switch to light theme" : "Switch to dark theme",
        icon: "theme",
        onSelect: onToggleTheme,
      },
      ...threads.slice(0, 20).map((t) => ({
        id: `thread-${t.thread_id}`,
        group: "Threads",
        label: t.title,
        hint: t.thread_id.slice(0, 8),
        icon: "thread" as const,
        onSelect: () => onSelectThread(t.thread_id),
      })),
    ];

    const q = query.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.group.toLowerCase().includes(q) ||
        (item.hint || "").toLowerCase().includes(q),
    );
  }, [
    threads,
    query,
    isDark,
    onNewThread,
    onSelectThread,
    onOpenInspector,
    onToggleTheme,
  ]);

  const clampedIndex = items.length === 0 ? 0 : Math.min(activeIndex, items.length - 1);

  const renderIcon = (icon: PaletteItem["icon"]) => {
    switch (icon) {
      case "new":
        return <Plus className="h-3.5 w-3.5 text-[var(--accent)]" strokeWidth={1.8} />;
      case "sources":
        return <FileText className="h-3.5 w-3.5" strokeWidth={1.6} />;
      case "memory":
        return <Database className="h-3.5 w-3.5" strokeWidth={1.6} />;
      case "tools":
        return <Wrench className="h-3.5 w-3.5" strokeWidth={1.6} />;
      case "theme":
        return isDark ? (
          <Sun className="h-3.5 w-3.5" strokeWidth={1.6} />
        ) : (
          <Moon className="h-3.5 w-3.5" strokeWidth={1.6} />
        );
      default:
        return <MessageSquare className="h-3.5 w-3.5" strokeWidth={1.6} />;
    }
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, string>)}
      aria-label="Quick switcher"
      onClose={() => {
        setQuery("");
        setActiveIndex(0);
        onClose();
      }}
      className="palette-dialog m-auto mt-[14vh] w-[min(520px,92vw)] rounded-[10px] border border-[var(--border)] bg-[var(--surface)] p-0 text-[var(--ink)] shadow-xl"
    >
      <div className="flex items-center gap-2 border-b border-[var(--border)] px-3.5 py-2.5">
        <Search className="h-4 w-4 text-[var(--ink-muted)]" strokeWidth={1.6} />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setActiveIndex(0);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setActiveIndex((i) => Math.min(items.length - 1, i + 1));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActiveIndex((i) => Math.max(0, i - 1));
            } else if (e.key === "Enter" && items[clampedIndex]) {
              e.preventDefault();
              items[clampedIndex].onSelect();
              onClose();
            }
          }}
          placeholder="Jump to thread, panel, or action..."
          className="flex-1 bg-transparent text-[14px] text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:outline-none"
        />
        <button
          type="button"
          onClick={onClose}
          aria-label="Close quick switcher"
          className="rounded-[4px] p-1 text-[var(--ink-muted)] hover:bg-[var(--hover)] hover:text-[var(--ink)] cursor-pointer"
        >
          <X className="h-3.5 w-3.5" strokeWidth={1.8} />
        </button>
      </div>

      <div className="max-h-[340px] overflow-y-auto p-1.5">
        {items.length === 0 ? (
          <p className="px-3 py-6 text-center text-[13px] text-[var(--ink-muted)]">
            No matching results.
          </p>
        ) : (
          <ul role="listbox" aria-label="Commands">
            {items.map((item, idx) => {
              const selected = idx === clampedIndex;
              return (
                <li key={item.id} role="option" aria-selected={selected}>
                  <button
                    type="button"
                    onMouseEnter={() => setActiveIndex(idx)}
                    onClick={() => {
                      item.onSelect();
                      onClose();
                    }}
                    className={`flex w-full items-center justify-between gap-3 rounded-[6px] px-2.5 py-2 text-left text-[13px] transition-colors duration-100 cursor-pointer ${
                      selected
                        ? "bg-[var(--hover)] text-[var(--ink)]"
                        : "text-[var(--ink-secondary)]"
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2.5">
                      <span className="shrink-0 text-[var(--ink-muted)]">
                        {renderIcon(item.icon)}
                      </span>
                      <span className="truncate">{item.label}</span>
                    </span>
                    <span className="shrink-0 font-mono text-[11px] text-[var(--ink-muted)]">
                      {item.hint || item.group}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-[var(--border)] px-3.5 py-1.5 font-mono text-[10.5px] text-[var(--ink-muted)]">
        <span>↑↓ navigate · enter select</span>
        <span>esc close</span>
      </div>
    </dialog>
  );
}
