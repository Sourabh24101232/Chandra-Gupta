"use client";

import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Download, Trash2, Upload, X } from "lucide-react";
import type {
  DocumentRecord,
  HealthResponse,
  InspectorTab,
  MemoryRecord,
  NoteStyle,
  RagMeta,
  ToolSummary,
  YouTubeNotesResponse,
} from "@/lib/types";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Tag, type TagTone } from "./ui/tag";

const TABS: { id: InspectorTab; label: string }[] = [
  { id: "verification", label: "Verify" },
  { id: "sources", label: "Sources" },
  { id: "memory", label: "Memory" },
  { id: "tools", label: "Tools" },
];

function verdictTone(verdict: string): TagTone {
  if (verdict === "correct") return "ok";
  if (verdict === "ambiguous") return "warn";
  if (verdict === "incorrect") return "error";
  return "neutral";
}

export function RagDrawer({
  tab,
  onTabChange,
  onClose,
  ragMeta,
  documents,
  ytNotes,
  ytLoading,
  sourceBusy,
  userId,
  onUserIdChange,
  memories,
  onDeleteMemory,
  tools,
  health,
  onUploadFile,
  onIngestUrl,
  onGenerateNotes,
}: {
  tab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  onClose: () => void;
  ragMeta: RagMeta | null;
  documents: DocumentRecord[];
  ytNotes: YouTubeNotesResponse | null;
  ytLoading: boolean;
  sourceBusy: boolean;
  userId: string;
  onUserIdChange: (next: string) => void;
  memories: MemoryRecord[];
  onDeleteMemory: (memoryId: string) => void;
  tools: ToolSummary[];
  health: HealthResponse | null;
  onUploadFile: (file: File) => void;
  onIngestUrl: (url: string) => void;
  onGenerateNotes: (url: string, style: NoteStyle, indexForQa: boolean) => void;
}) {
  const [urlInput, setUrlInput] = useState("");
  const [ytUrl, setYtUrl] = useState("");
  const [ytStyle, setYtStyle] = useState<NoteStyle>("detailed");
  const [ytIndex, setYtIndex] = useState(true);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const downloadNotes = () => {
    if (!ytNotes) return;
    const blob = new Blob([ytNotes.notes_markdown], {
      type: "text/markdown;charset=utf-8",
    });
    const href = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = href;
    link.download = `youtube-${ytNotes.video_id}.md`;
    link.click();
    URL.revokeObjectURL(href);
  };

  return (
    <aside className="flex h-full w-full flex-col bg-[var(--rail)] text-[var(--ink)]">
      {/* Header + Tabs */}
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-[var(--border)] px-3">
        <div role="tablist" aria-label="Inspector sections" className="flex h-full items-center gap-3">
          {TABS.map((t) => {
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => onTabChange(t.id)}
                className={`relative flex h-full items-center text-[12.5px] font-medium transition-colors duration-150 cursor-pointer ${
                  active
                    ? "text-[var(--ink)]"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink-secondary)]"
                }`}
              >
                {t.label}
                {active ? (
                  <span className="absolute right-0 bottom-[-1px] left-0 h-[1.5px] bg-[var(--accent)]" />
                ) : null}
              </button>
            );
          })}
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={onClose}
          aria-label="Close inspector"
        >
          <X className="h-4 w-4" strokeWidth={1.6} />
        </Button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto px-4 py-4">
        {tab === "verification" ? (
          !ragMeta ? (
            <div className="py-10 text-center">
              <p className="text-[13px] text-[var(--ink-secondary)]">
                No retrieval verification yet.
              </p>
              <p className="mt-1 text-[12px] text-[var(--ink-muted)]">
                Upload a source and ask a question to inspect CRAG scoring,
                grounding, and citations.
              </p>
            </div>
          ) : (
            <div className="space-y-5">
              <div>
                <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                  CRAG Verdict
                </p>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Tag tone={verdictTone(ragMeta.verdict)}>
                    {ragMeta.verdict}
                  </Tag>
                  <Tag tone={ragMeta.used_web_fallback ? "warn" : "neutral"}>
                    web fallback: {ragMeta.used_web_fallback ? "yes" : "no"}
                  </Tag>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-[6px] border border-[var(--border)] bg-[var(--surface)] px-3 py-2">
                  <p className="font-mono text-[10.5px] text-[var(--ink-muted)]">
                    Grounding (IsSup)
                  </p>
                  <p className="mt-1 font-mono text-[12px] text-[var(--ink)]">
                    {ragMeta.grounding || "n/a"}
                  </p>
                </div>
                <div className="rounded-[6px] border border-[var(--border)] bg-[var(--surface)] px-3 py-2">
                  <p className="font-mono text-[10.5px] text-[var(--ink-muted)]">
                    Useful (IsUse)
                  </p>
                  <p className="mt-1 font-mono text-[12px] text-[var(--ink)]">
                    {ragMeta.useful === undefined
                      ? "n/a"
                      : ragMeta.useful
                        ? "true"
                        : "false"}
                  </p>
                </div>
              </div>

              <div>
                <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                  Cited Sources ({ragMeta.sources?.length || 0})
                </p>
                {ragMeta.sources && ragMeta.sources.length > 0 ? (
                  <ul className="divide-y divide-[var(--border)] rounded-[6px] border border-[var(--border)] bg-[var(--surface)]">
                    {ragMeta.sources.map((src, i) => (
                      <li key={`${src.source}-${i}`} className="px-3 py-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate font-mono text-[11.5px] text-[var(--ink)]">
                            {src.source}
                          </span>
                          <Tag tone="neutral">
                            {(src.source_type || "doc").toUpperCase()}
                          </Tag>
                        </div>
                        {src.page !== undefined ? (
                          <p className="mt-0.5 font-mono text-[10.5px] text-[var(--ink-muted)]">
                            page {src.page}
                          </p>
                        ) : null}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-[12.5px] text-[var(--ink-muted)]">
                    No document citations attached.
                  </p>
                )}
              </div>

              {ragMeta.trace_notes && ragMeta.trace_notes.length > 0 ? (
                <div>
                  <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                    Pipeline Trace
                  </p>
                  <ol className="space-y-1.5 border-l border-[var(--border)] pl-3 font-mono text-[11.5px] text-[var(--ink-secondary)]">
                    {ragMeta.trace_notes.map((note, idx) => (
                      <li key={idx}>{note}</li>
                    ))}
                  </ol>
                </div>
              ) : null}
            </div>
          )
        ) : null}

        {tab === "sources" ? (
          <div className="space-y-6">
            {/* File Dropzone */}
            <div>
              <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                Upload Document
              </p>
              <input
                ref={fileRef}
                type="file"
                accept=".pdf,.txt,.md,.docx"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) onUploadFile(file);
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                disabled={sourceBusy}
                onClick={() => fileRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) onUploadFile(file);
                }}
                className={`flex w-full flex-col items-center justify-center rounded-[7px] border border-dashed px-4 py-5 text-center transition-colors duration-150 cursor-pointer disabled:opacity-50 ${
                  dragging
                    ? "border-[var(--accent)] bg-[var(--accent-subtle)]"
                    : "border-[var(--border-strong)] bg-[var(--surface)] hover:border-[var(--ink-muted)]"
                }`}
              >
                <Upload
                  className="mb-1.5 h-4 w-4 text-[var(--ink-muted)]"
                  strokeWidth={1.6}
                />
                <span className="text-[12.5px] font-medium text-[var(--ink)]">
                  {sourceBusy ? "Indexing…" : "Drop file or click to upload"}
                </span>
                <span className="mt-0.5 font-mono text-[10.5px] text-[var(--ink-muted)]">
                  .pdf · .txt · .md · .docx
                </span>
              </button>
            </div>

            {/* Web URL */}
            <div>
              <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                Add Web URL
              </p>
              <div className="flex gap-1.5">
                <Input
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && urlInput.trim()) {
                      onIngestUrl(urlInput.trim());
                      setUrlInput("");
                    }
                  }}
                  placeholder="https://example.com/article"
                  disabled={sourceBusy}
                />
                <Button
                  size="md"
                  disabled={sourceBusy || !urlInput.trim()}
                  onClick={() => {
                    onIngestUrl(urlInput.trim());
                    setUrlInput("");
                  }}
                >
                  Add
                </Button>
              </div>
            </div>

            {/* Indexed Sources */}
            <div>
              <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                Indexed in Thread ({documents.length})
              </p>
              {documents.length === 0 ? (
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  No sources indexed for this thread yet.
                </p>
              ) : (
                <ul className="divide-y divide-[var(--border)] rounded-[6px] border border-[var(--border)] bg-[var(--surface)]">
                  {documents.map((doc, idx) => (
                    <li key={`${doc.source_name}-${idx}`} className="px-3 py-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-mono text-[11.5px] text-[var(--ink)]">
                          {doc.source_name}
                        </span>
                        <Tag tone="neutral">{doc.source_type.toUpperCase()}</Tag>
                      </div>
                      <p className="mt-0.5 font-mono text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                        {doc.chunk_count} chunks · {doc.item_count} items
                      </p>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {/* YouTube Notes */}
            <div className="border-t border-[var(--border)] pt-5">
              <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                YouTube Transcript Notes
              </p>
              <div className="space-y-2">
                <Input
                  value={ytUrl}
                  onChange={(e) => setYtUrl(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=..."
                  disabled={ytLoading}
                />
                <div className="flex items-center gap-2">
                  <select
                    value={ytStyle}
                    onChange={(e) => setYtStyle(e.target.value as NoteStyle)}
                    aria-label="Note style"
                    className="h-8 flex-1 rounded-[5px] border border-[var(--border)] bg-[var(--surface)] px-2 text-[12.5px] text-[var(--ink)] focus:border-[var(--accent)] focus:outline-none"
                  >
                    <option value="detailed">Detailed notes</option>
                    <option value="exam_prep">Exam prep</option>
                    <option value="executive">Executive brief</option>
                  </select>
                  <Button
                    variant="primary"
                    size="md"
                    disabled={ytLoading || !ytUrl.trim()}
                    onClick={() => onGenerateNotes(ytUrl.trim(), ytStyle, ytIndex)}
                  >
                    {ytLoading ? "Working…" : "Generate"}
                  </Button>
                </div>
                <label className="flex items-center gap-2 text-[12px] text-[var(--ink-secondary)] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={ytIndex}
                    onChange={(e) => setYtIndex(e.target.checked)}
                    className="accent-[var(--accent)]"
                  />
                  Index transcript for follow-up Q&amp;A
                </label>
              </div>

              {ytNotes ? (
                <div className="mt-4 rounded-[6px] border border-[var(--border)] bg-[var(--surface)]">
                  <div className="flex items-center justify-between border-b border-[var(--border)] px-3 py-2">
                    <span className="font-mono text-[11px] text-[var(--ink-secondary)]">
                      {ytNotes.video_id} · {ytNotes.duration_label}
                    </span>
                    <Button variant="ghost" size="sm" onClick={downloadNotes}>
                      <Download className="h-3.5 w-3.5" strokeWidth={1.6} />
                      .md
                    </Button>
                  </div>
                  <div className="prose-cg max-h-[340px] overflow-y-auto px-3 py-3 text-[13px] leading-[1.55]">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {ytNotes.notes_markdown}
                    </ReactMarkdown>
                  </div>
                </div>
              ) : null}
            </div>
          </div>
        ) : null}

        {tab === "memory" ? (
          <div className="space-y-4">
            <div>
              <label
                htmlFor="ltm-user-id"
                className="mb-1.5 block text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase"
              >
                User Profile ID
              </label>
              <Input
                id="ltm-user-id"
                value={userId}
                onChange={(e) => onUserIdChange(e.target.value)}
                placeholder="default-user"
                className="font-mono text-[12.5px]"
              />
              <p className="mt-1.5 text-[11.5px] text-[var(--ink-muted)]">
                {health?.persistence.ltm_enabled
                  ? "Cross-thread memories are stored in PostgreSQL and deduplicated automatically."
                  : "Long-term memory is inactive on SQLite fallback. Start Docker PostgreSQL to enable it."}
              </p>
            </div>

            <div>
              <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                Saved Facts ({memories.length})
              </p>
              {memories.length === 0 ? (
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  No durable memories recorded for this user yet.
                </p>
              ) : (
                <ul className="divide-y divide-[var(--border)] rounded-[6px] border border-[var(--border)] bg-[var(--surface)]">
                  {memories.map((mem) => (
                    <li
                      key={mem.id}
                      className="group flex items-start justify-between gap-2 px-3 py-2.5"
                    >
                      <span className="text-[12.5px] leading-[1.45] text-[var(--ink)]">
                        {mem.text}
                      </span>
                      <button
                        type="button"
                        onClick={() => onDeleteMemory(mem.id)}
                        aria-label="Delete memory"
                        className="shrink-0 rounded-[4px] p-1 text-[var(--ink-muted)] opacity-0 transition-opacity duration-150 hover:bg-[var(--status-error-bg)] hover:text-[var(--status-error)] focus-visible:opacity-100 group-hover:opacity-100 cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        ) : null}

        {tab === "tools" ? (
          <div className="space-y-5">
            <div>
              <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                Runtime Status
              </p>
              <div className="space-y-1.5 rounded-[6px] border border-[var(--border)] bg-[var(--surface)] p-3 font-mono text-[11.5px]">
                <div className="flex items-center justify-between">
                  <span className="text-[var(--ink-secondary)]">persistence</span>
                  <span className="text-[var(--ink)]">
                    {health?.persistence.backend || "unknown"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[var(--ink-secondary)]">ltm store</span>
                  <span className="text-[var(--ink)]">
                    {health?.persistence.ltm_enabled ? "enabled" : "off"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[var(--ink-secondary)]">langsmith</span>
                  <span className="text-[var(--ink)]">
                    {health?.tracing.enabled
                      ? health.tracing.project
                      : "off"}
                  </span>
                </div>
              </div>
              {health?.persistence.error ? (
                <p className="mt-1.5 text-[11.5px] text-[var(--status-warn)]">
                  {health.persistence.error}
                </p>
              ) : null}
            </div>

            {health && health.mcp_servers.length > 0 ? (
              <div>
                <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                  MCP Servers
                </p>
                <ul className="divide-y divide-[var(--border)] rounded-[6px] border border-[var(--border)] bg-[var(--surface)]">
                  {health.mcp_servers.map((srv) => (
                    <li key={srv.server} className="px-3 py-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[12px] text-[var(--ink)]">
                          {srv.server}
                        </span>
                        <Tag tone={srv.status === "connected" ? "ok" : "error"}>
                          {srv.status}
                        </Tag>
                      </div>
                      <p className="mt-0.5 font-mono text-[10.5px] text-[var(--ink-muted)]">
                        {srv.transport}
                        {srv.status === "connected"
                          ? ` · ${srv.tool_names.length} tools`
                          : srv.error
                            ? ` · ${srv.error}`
                            : ""}
                      </p>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            <div>
              <p className="mb-2 text-[11px] font-medium tracking-[0.03em] text-[var(--ink-muted)] uppercase">
                Registered Tools ({tools.length})
              </p>
              {tools.length === 0 ? (
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  No tools reported yet.
                </p>
              ) : (
                <ul className="divide-y divide-[var(--border)] rounded-[6px] border border-[var(--border)] bg-[var(--surface)]">
                  {tools.map((tool) => (
                    <li key={tool.name} className="px-3 py-2.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-mono text-[12px] font-medium text-[var(--ink)]">
                          {tool.name}
                        </span>
                        <Tag tone="neutral">{tool.source}</Tag>
                        {tool.requires_approval ? (
                          <Tag tone="warn">approval</Tag>
                        ) : null}
                      </div>
                      <p className="mt-1 text-[12px] leading-[1.45] text-[var(--ink-secondary)]">
                        {tool.description}
                      </p>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        ) : null}
      </div>
    </aside>
  );
}
