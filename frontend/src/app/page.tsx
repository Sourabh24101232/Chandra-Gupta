"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Menu,
  Moon,
  PanelLeftOpen,
  PanelRightOpen,
  Sun,
} from "lucide-react";
import {
  deleteMemory,
  deleteThread,
  fetchHealth,
  fetchMemories,
  fetchPendingApproval,
  fetchThreadDocuments,
  fetchThreadMessages,
  fetchThreads,
  fetchTools,
  generateYouTubeNotes,
  ingestUrl,
  streamSse,
  uploadDocument,
} from "@/lib/api";
import type {
  ContextInfo,
  DocumentRecord,
  HealthResponse,
  InspectorTab,
  MemoryRecord,
  NoteStyle,
  PendingApprovalPayload,
  RagMeta,
  ThreadSummary,
  ToolSummary,
  UiMessage,
  YouTubeNotesResponse,
} from "@/lib/types";
import { ApprovalBar } from "@/components/approval-bar";
import { ChatThread } from "@/components/chat-thread";
import { CommandPalette } from "@/components/command-palette";
import { Composer } from "@/components/composer";
import { RagDrawer } from "@/components/rag-drawer";
import { Sidebar } from "@/components/sidebar";
import { Button } from "@/components/ui/button";
import { OverlayBackdrop } from "@/components/ui/drawer";

function makeId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

const DEFAULT_CONTEXT: ContextInfo = {
  has_summary: false,
  summary: "",
  message_count: 0,
  estimated_tokens: 0,
};

function getSystemIsDark(): boolean {
  if (typeof window === "undefined") return false;
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

export default function WorkspacePage() {
  const [threadId, setThreadId] = useState<string>("");
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [contextInfo, setContextInfo] = useState<ContextInfo>(DEFAULT_CONTEXT);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [pendingApproval, setPendingApproval] =
    useState<PendingApprovalPayload | null>(null);
  const [latestRagMeta, setLatestRagMeta] = useState<RagMeta | null>(null);
  const [ytNotes, setYtNotes] = useState<YouTubeNotesResponse | null>(null);
  const [ytLoading, setYtLoading] = useState(false);
  const [sourceBusy, setSourceBusy] = useState(false);

  const [userId, setUserId] = useState("default-user");
  const [memories, setMemories] = useState<MemoryRecord[]>([]);
  const [tools, setTools] = useState<ToolSummary[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [streaming, setStreaming] = useState(false);
  const [notice, setNotice] = useState<{
    tone: "error" | "ok";
    text: string;
  } | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("verification");
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [isDark, setIsDark] = useState(false);

  const streamAbortRef = useRef<AbortController | null>(null);

  // Sync rendered theme state with <meta name="color-scheme"> and OS preference.
  useEffect(() => {
    const sync = () => {
      const meta = document.querySelector<HTMLMetaElement>(
        'meta[name="color-scheme"]',
      );
      const val = meta?.content || "light dark";
      setIsDark(val === "dark" ? true : val === "light" ? false : getSystemIsDark());
    };
    sync();

    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", sync);
    window.addEventListener("storage", sync);
    return () => {
      mq.removeEventListener("change", sync);
      window.removeEventListener("storage", sync);
    };
  }, []);

  // Two-state color-scheme toggle: revert to system when target matches OS.
  const toggleTheme = useCallback(() => {
    const meta = document.querySelector<HTMLMetaElement>(
      'meta[name="color-scheme"]',
    );
    const systemDark = getSystemIsDark();
    const targetDark = !isDark;
    const nextMeta =
      targetDark === systemDark ? "light dark" : targetDark ? "dark" : "light";

    if (meta) meta.content = nextMeta;
    try {
      if (nextMeta === "light dark") {
        localStorage.removeItem("color-scheme");
      } else {
        localStorage.setItem("color-scheme", nextMeta);
      }
    } catch {
      // Ignore storage failures.
    }
    setIsDark(targetDark);
  }, [isDark]);

  // Global keyboard shortcuts: Cmd/Ctrl+K palette, Esc closes inspector.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (e.key === "Escape" && !paletteOpen) {
        if (mobileSidebarOpen) setMobileSidebarOpen(false);
        else if (inspectorOpen) setInspectorOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [paletteOpen, mobileSidebarOpen, inspectorOpen]);

  const showNotice = useCallback((text: string, tone: "error" | "ok" = "error") => {
    setNotice({ tone, text });
    if (tone === "ok") {
      setTimeout(() => {
        setNotice((cur) => (cur?.text === text ? null : cur));
      }, 3200);
    }
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([fetchHealth(), fetchTools(), fetchThreads()])
      .then(([h, t, list]) => {
        if (!active) return;
        setHealth(h);
        setTools(t);
        setThreads(list);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setHealth(null);
        showNotice(
          err instanceof Error
            ? `Backend unreachable: ${err.message}`
            : "Backend API unreachable at localhost:8000.",
        );
      });
    return () => {
      active = false;
    };
  }, [showNotice]);

  useEffect(() => {
    let active = true;
    const cleaned = userId.trim() || "default-user";
    fetchMemories(cleaned)
      .then((rows) => {
        if (active) setMemories(rows);
      })
      .catch(() => {
        if (active) setMemories([]);
      });
    return () => {
      active = false;
    };
  }, [userId]);

  const abortActiveStream = useCallback(() => {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
    }
    setStreaming(false);
  }, []);

  const handleNewThread = useCallback(() => {
    abortActiveStream();
    setThreadId(makeId());
    setMessages([]);
    setContextInfo(DEFAULT_CONTEXT);
    setDocuments([]);
    setPendingApproval(null);
    setLatestRagMeta(null);
    setYtNotes(null);
    setNotice(null);
    setMobileSidebarOpen(false);
  }, [abortActiveStream]);

  const handleSelectThread = useCallback(
    async (targetId: string) => {
      abortActiveStream();
      setThreadId(targetId);
      setMobileSidebarOpen(false);
      setNotice(null);
      setYtNotes(null);
      try {
        const [history, approval, docs] = await Promise.all([
          fetchThreadMessages(targetId),
          fetchPendingApproval(targetId),
          fetchThreadDocuments(targetId),
        ]);
        setMessages(
          history.messages.map((m, idx) => ({
            id: `${targetId}-${idx}`,
            role: m.role,
            content: m.content,
          })),
        );
        setContextInfo(history.context);
        setPendingApproval(approval.pending ? approval.approval : null);
        setDocuments(docs);
      } catch (err) {
        showNotice(
          err instanceof Error ? err.message : "Could not load thread history.",
        );
      }
    },
    [abortActiveStream, showNotice],
  );

  const handleDeleteThread = useCallback(
    async (targetId: string) => {
      try {
        await deleteThread(targetId);
        setThreads((prev) => prev.filter((t) => t.thread_id !== targetId));
        if (targetId === threadId) {
          handleNewThread();
        }
      } catch (err) {
        showNotice(err instanceof Error ? err.message : "Delete failed.");
      }
    },
    [threadId, handleNewThread, showNotice],
  );

  const consumeEventStream = useCallback(
    async (
      path: string,
      payload: Record<string, unknown>,
      activeThreadId: string,
    ) => {
      abortActiveStream();
      const controller = new AbortController();
      streamAbortRef.current = controller;
      setStreaming(true);
      setNotice(null);

      const assistantMsgId = makeId();
      setMessages((prev) => [
        ...prev,
        {
          id: assistantMsgId,
          role: "assistant",
          content: "",
          toolSteps: [],
          streaming: true,
        },
      ]);

      try {
        for await (const event of streamSse(path, payload, controller.signal)) {
          if (event.type === "token") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, content: m.content + event.data }
                  : m,
              ),
            );
          } else if (event.type === "tool_start") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      toolSteps: [
                        ...(m.toolSteps || []),
                        { name: event.data, status: "running" },
                      ],
                    }
                  : m,
              ),
            );
          } else if (event.type === "tool_end") {
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id !== assistantMsgId) return m;
                const steps = [...(m.toolSteps || [])];
                const idx = steps.findIndex(
                  (s) => s.name === event.data && s.status === "running",
                );
                if (idx >= 0) steps[idx] = { ...steps[idx], status: "done" };
                return { ...m, toolSteps: steps };
              }),
            );
          } else if (event.type === "rag_meta") {
            setLatestRagMeta(event.data);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, ragMeta: event.data } : m,
              ),
            );
          } else if (event.type === "approval_required") {
            setPendingApproval(event.data);
          } else if (event.type === "error") {
            showNotice(event.data.message || "Streaming error occurred.");
          }
        }
      } catch (err) {
        if ((err as { name?: string })?.name !== "AbortError") {
          showNotice(
            err instanceof Error ? err.message : "Lost connection to stream.",
          );
        }
      } finally {
        setMessages((prev) =>
          prev
            .map((m) => (m.id === assistantMsgId ? { ...m, streaming: false } : m))
            .filter(
              (m) =>
                m.role === "user" ||
                Boolean(m.content) ||
                Boolean(m.ragMeta) ||
                Boolean(m.toolSteps?.length),
            ),
        );
        setStreaming(false);
        streamAbortRef.current = null;

        try {
          const [list, history, mems] = await Promise.all([
            fetchThreads(),
            fetchThreadMessages(activeThreadId),
            fetchMemories(userId.trim() || "default-user"),
          ]);
          setThreads(list);
          setContextInfo(history.context);
          setMemories(mems);
        } catch {
          // Non-fatal metadata refresh.
        }
      }
    },
    [abortActiveStream, showNotice, userId],
  );

  const ensureThreadId = useCallback((): string => {
    if (threadId) return threadId;
    const fresh = makeId();
    setThreadId(fresh);
    return fresh;
  }, [threadId]);

  const handleSend = useCallback(
    async (text: string) => {
      if (pendingApproval) return;
      const activeId = ensureThreadId();
      setMessages((prev) => [
        ...prev,
        { id: makeId(), role: "user", content: text },
      ]);
      await consumeEventStream(
        "/chat/stream",
        {
          message: text,
          thread_id: activeId,
          user_id: userId.trim() || "default-user",
        },
        activeId,
      );
    },
    [ensureThreadId, userId, pendingApproval, consumeEventStream],
  );

  const handleApprovalDecision = useCallback(
    async (action: "approve" | "reject", reason: string) => {
      const activeId = ensureThreadId();
      setPendingApproval(null);
      await consumeEventStream(
        `/approvals/${encodeURIComponent(activeId)}/resume`,
        {
          action,
          reason,
          user_id: userId.trim() || "default-user",
        },
        activeId,
      );
    },
    [ensureThreadId, userId, consumeEventStream],
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      const activeId = ensureThreadId();
      setSourceBusy(true);
      setNotice(null);
      try {
        await uploadDocument(activeId, file);
        const [docs, list] = await Promise.all([
          fetchThreadDocuments(activeId),
          fetchThreads(),
        ]);
        setDocuments(docs);
        setThreads(list);
        showNotice(`Indexed ${file.name}.`, "ok");
      } catch (err) {
        showNotice(err instanceof Error ? err.message : "Upload failed.");
      } finally {
        setSourceBusy(false);
      }
    },
    [ensureThreadId, showNotice],
  );

  const handleIngestUrl = useCallback(
    async (url: string) => {
      const activeId = ensureThreadId();
      setSourceBusy(true);
      setNotice(null);
      try {
        await ingestUrl(activeId, url);
        const [docs, list] = await Promise.all([
          fetchThreadDocuments(activeId),
          fetchThreads(),
        ]);
        setDocuments(docs);
        setThreads(list);
        showNotice("Indexed web page.", "ok");
      } catch (err) {
        showNotice(err instanceof Error ? err.message : "URL indexing failed.");
      } finally {
        setSourceBusy(false);
      }
    },
    [ensureThreadId, showNotice],
  );

  const handleGenerateNotes = useCallback(
    async (url: string, style: NoteStyle = "detailed", indexForQa = true) => {
      const activeId = ensureThreadId();
      setYtLoading(true);
      setInspectorTab("sources");
      setInspectorOpen(true);
      setNotice(null);
      try {
        const res = await generateYouTubeNotes({
          url,
          thread_id: activeId,
          style,
          index_for_qa: indexForQa,
        });
        setYtNotes(res);
        if (res.indexed_for_qa) {
          const [docs, list] = await Promise.all([
            fetchThreadDocuments(activeId),
            fetchThreads(),
          ]);
          setDocuments(docs);
          setThreads(list);
        }
        showNotice(`Notes ready for ${res.video_id}.`, "ok");
      } catch (err) {
        showNotice(
          err instanceof Error ? err.message : "YouTube notes failed.",
        );
      } finally {
        setYtLoading(false);
      }
    },
    [ensureThreadId, showNotice],
  );

  const handleDeleteMemory = useCallback(
    async (memoryId: string) => {
      const cleaned = userId.trim() || "default-user";
      try {
        await deleteMemory(cleaned, memoryId);
        setMemories((prev) => prev.filter((m) => m.id !== memoryId));
      } catch (err) {
        showNotice(err instanceof Error ? err.message : "Memory delete failed.");
      }
    },
    [userId, showNotice],
  );

  const openInspector = useCallback((tab: InspectorTab) => {
    setInspectorTab(tab);
    setInspectorOpen(true);
    setMobileSidebarOpen(false);
  }, []);

  const activeTitle =
    threads.find((t) => t.thread_id === threadId)?.title || "New thread";

  const sidebarContent = (
    <Sidebar
      threads={threads}
      activeThreadId={threadId}
      health={health}
      onNewThread={handleNewThread}
      onSelectThread={handleSelectThread}
      onDeleteThread={handleDeleteThread}
      onOpenInspector={openInspector}
      onCollapse={() => {
        setSidebarOpen(false);
        setMobileSidebarOpen(false);
      }}
      onOpenPalette={() => setPaletteOpen(true)}
    />
  );

  const inspectorContent = (
    <RagDrawer
      tab={inspectorTab}
      onTabChange={setInspectorTab}
      onClose={() => setInspectorOpen(false)}
      ragMeta={latestRagMeta}
      documents={documents}
      ytNotes={ytNotes}
      ytLoading={ytLoading}
      sourceBusy={sourceBusy}
      userId={userId}
      onUserIdChange={setUserId}
      memories={memories}
      onDeleteMemory={handleDeleteMemory}
      tools={tools}
      health={health}
      onUploadFile={handleUploadFile}
      onIngestUrl={handleIngestUrl}
      onGenerateNotes={handleGenerateNotes}
    />
  );

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-[var(--canvas)] text-[var(--ink)]">
      {/* Desktop Left Rail */}
      {sidebarOpen ? (
        <div className="hidden h-full w-[256px] shrink-0 border-r border-[var(--border)] lg:block">
          {sidebarContent}
        </div>
      ) : null}

      {/* Mobile Left Rail */}
      <OverlayBackdrop
        open={mobileSidebarOpen}
        onClose={() => setMobileSidebarOpen(false)}
        side="left"
      >
        {sidebarContent}
      </OverlayBackdrop>

      {/* Center Editorial Workspace */}
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-[var(--border)] px-3 sm:px-4">
          <div className="flex min-w-0 items-center gap-2">
            <Button
              variant="ghost"
              size="icon"
              className="lg:hidden"
              onClick={() => setMobileSidebarOpen(true)}
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" strokeWidth={1.6} />
            </Button>

            {!sidebarOpen ? (
              <Button
                variant="ghost"
                size="icon"
                className="hidden lg:inline-flex"
                onClick={() => setSidebarOpen(true)}
                aria-label="Expand sidebar"
                title="Expand sidebar"
              >
                <PanelLeftOpen className="h-4 w-4" strokeWidth={1.6} />
              </Button>
            ) : null}

            <span className="truncate text-[13.5px] font-medium text-[var(--ink)]">
              {activeTitle}
            </span>

            {contextInfo.message_count > 0 ? (
              <span className="hidden shrink-0 font-mono text-[11px] text-[var(--ink-muted)] tabular-nums sm:inline">
                ~{contextInfo.estimated_tokens} tok
                {contextInfo.has_summary ? " · summarized" : ""}
              </span>
            ) : null}
          </div>

          <div className="flex items-center gap-1">
            <Button
              variant="ghost"
              size="icon"
              onClick={toggleTheme}
              aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
              title={isDark ? "Light mode" : "Dark mode"}
            >
              {isDark ? (
                <Sun className="h-4 w-4" strokeWidth={1.6} />
              ) : (
                <Moon className="h-4 w-4" strokeWidth={1.6} />
              )}
            </Button>

            {!inspectorOpen ? (
              <Button
                variant="ghost"
                size="sm"
                onClick={() => openInspector(inspectorTab)}
                aria-label="Open inspector panel"
              >
                <PanelRightOpen className="h-4 w-4" strokeWidth={1.6} />
                <span className="hidden sm:inline">Inspect</span>
              </Button>
            ) : null}
          </div>
        </header>

        {notice ? (
          <div
            role="status"
            className={`flex items-center justify-between border-b px-4 py-2 text-[12.5px] ${
              notice.tone === "error"
                ? "border-[var(--status-error-border)] bg-[var(--status-error-bg)] text-[var(--status-error)]"
                : "border-[var(--status-ok-border)] bg-[var(--status-ok-bg)] text-[var(--status-ok)]"
            }`}
          >
            <span className="truncate">{notice.text}</span>
            <button
              type="button"
              onClick={() => setNotice(null)}
              className="ml-3 shrink-0 font-mono text-[11px] underline cursor-pointer"
            >
              dismiss
            </button>
          </div>
        ) : null}

        <ChatThread
          messages={messages}
          onPickStarter={handleSend}
          onInspectRag={(meta) => {
            setLatestRagMeta(meta);
            openInspector("verification");
          }}
        />

        <div className="shrink-0 px-4 pt-2 pb-4">
          {pendingApproval ? (
            <ApprovalBar
              approval={pendingApproval}
              disabled={streaming}
              onDecision={handleApprovalDecision}
            />
          ) : null}
          <Composer
            streaming={streaming}
            disabled={Boolean(pendingApproval)}
            onSend={handleSend}
            onStop={abortActiveStream}
            onUploadFile={handleUploadFile}
            onOpenSources={() => openInspector("sources")}
            onQuickUrl={(url, mode) => {
              if (mode === "youtube") {
                handleGenerateNotes(url, "detailed", true);
              } else {
                openInspector("sources");
                handleIngestUrl(url);
              }
            }}
          />
        </div>
      </main>

      {/* Desktop Right Inspector Drawer */}
      {inspectorOpen ? (
        <div className="hidden h-full w-[340px] shrink-0 border-l border-[var(--border)] lg:block">
          {inspectorContent}
        </div>
      ) : null}

      {/* Mobile Right Inspector Drawer */}
      <OverlayBackdrop
        open={inspectorOpen}
        onClose={() => setInspectorOpen(false)}
        side="right"
      >
        {inspectorContent}
      </OverlayBackdrop>

      <CommandPalette
        open={paletteOpen}
        threads={threads}
        isDark={isDark}
        onClose={() => setPaletteOpen(false)}
        onNewThread={handleNewThread}
        onSelectThread={handleSelectThread}
        onOpenInspector={openInspector}
        onToggleTheme={toggleTheme}
      />
    </div>
  );
}
