"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
} from "lucide-react";
import type { RagMeta, ToolStep, UiMessage } from "@/lib/types";
import { Tag, type TagTone } from "./ui/tag";

const STARTERS = [
  {
    label: "Query an uploaded PDF, Markdown spec, or web page",
    prompt: "Summarize the key architecture decisions and trade-offs from my indexed sources.",
  },
  {
    label: "Turn a YouTube lecture into structured timestamped notes",
    prompt: "What happens when I paste a YouTube link for notes?",
  },
  {
    label: "Run a precise compound interest calculation or unit conversion",
    prompt: "Calculate compound interest on 10000 at 8% for 5 years compounded monthly.",
  },
  {
    label: "Save a concise Markdown note to disk with approval review",
    prompt: "Save a short Markdown checklist for launching a FastAPI service as launch-checklist.md.",
  },
];

function verdictTone(verdict: string): TagTone {
  if (verdict === "correct") return "ok";
  if (verdict === "ambiguous") return "warn";
  if (verdict === "incorrect") return "error";
  return "neutral";
}

function CopyButton({ value, label = "Copy" }: { value: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      // Clipboard may be blocked on non-HTTPS origins.
    }
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      aria-label={label}
      className="inline-flex items-center gap-1 rounded-[4px] px-1.5 py-0.5 font-mono text-[11px] text-[var(--ink-muted)] transition-colors duration-150 hover:bg-[var(--hover)] hover:text-[var(--ink)] cursor-pointer"
    >
      {copied ? (
        <>
          <Check className="h-3 w-3 text-[var(--status-ok)]" strokeWidth={2} />
          copied
        </>
      ) : (
        <>
          <Copy className="h-3 w-3" strokeWidth={1.6} />
          copy
        </>
      )}
    </button>
  );
}

function ToolStepsLine({ steps }: { steps: ToolStep[] }) {
  const [expanded, setExpanded] = useState(false);
  if (steps.length === 0) return null;

  const running = steps.some((s) => s.status === "running");
  const label = running
    ? `running ${steps.find((s) => s.status === "running")?.name}…`
    : `${steps.length} tool ${steps.length === 1 ? "step" : "steps"}`;

  return (
    <div className="mb-2">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="inline-flex items-center gap-1 font-mono text-[11.5px] text-[var(--ink-muted)] transition-colors duration-150 hover:text-[var(--ink)] cursor-pointer"
      >
        {expanded ? (
          <ChevronDown className="h-3 w-3" strokeWidth={1.8} />
        ) : (
          <ChevronRight className="h-3 w-3" strokeWidth={1.8} />
        )}
        <span>{label}</span>
      </button>

      {expanded ? (
        <ul className="mt-1.5 space-y-1 border-l border-[var(--border)] pl-3 font-mono text-[11.5px] text-[var(--ink-secondary)]">
          {steps.map((step, i) => (
            <li key={`${step.name}-${i}`} className="flex items-center gap-2">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  step.status === "running"
                    ? "bg-[var(--accent)]"
                    : "bg-[var(--status-ok)]"
                }`}
              />
              <span>{step.name}</span>
              <span className="text-[var(--ink-muted)]">{step.status}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function MarkdownBody({ content }: { content: string }) {
  return (
    <div className="prose-cg">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          pre({ children }) {
            let raw = "";
            if (
              children &&
              typeof children === "object" &&
              "props" in children &&
              children.props &&
              typeof (children.props as { children?: unknown }).children === "string"
            ) {
              raw = (children.props as { children: string }).children;
            }
            return (
              <div className="cg-codeblock">
                <div className="cg-codeblock-head">
                  <span className="font-mono text-[10.5px] text-[var(--ink-muted)]">
                    code
                  </span>
                  {raw ? <CopyButton value={raw.replace(/\n$/, "")} label="Copy code" /> : null}
                </div>
                <pre>{children}</pre>
              </div>
            );
          },
          a({ href, children }) {
            return (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="underline decoration-[var(--border-strong)] underline-offset-[3px] hover:decoration-[var(--accent)]"
              >
                {children}
              </a>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

export function ChatThread({
  messages,
  onPickStarter,
  onInspectRag,
}: {
  messages: UiMessage[];
  onPickStarter: (prompt: string) => void;
  onInspectRag: (meta: RagMeta) => void;
}) {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "auto", block: "end" });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-5 py-12">
        <div className="w-full max-w-[560px]">
          <h1 className="text-[22px] font-medium tracking-[-0.025em] text-[var(--ink)]">
            Where should we start?
          </h1>
          <p className="mt-1.5 text-[14px] text-[var(--ink-secondary)]">
            Grounded Q&amp;A with hybrid retrieval, verification checks, notes,
            and reviewable tool calls.
          </p>

          <ul className="mt-7 divide-y divide-[var(--border)] border-y border-[var(--border)]">
            {STARTERS.map((starter) => (
              <li key={starter.label}>
                <button
                  type="button"
                  onClick={() => onPickStarter(starter.prompt)}
                  className="group flex w-full items-center justify-between gap-4 py-3 text-left text-[13.5px] text-[var(--ink-secondary)] transition-colors duration-150 hover:text-[var(--ink)] cursor-pointer"
                >
                  <span>{starter.label}</span>
                  <ArrowUpRight
                    className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)] transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[var(--accent)]"
                    strokeWidth={1.6}
                  />
                </button>
              </li>
            ))}
          </ul>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto px-5 py-8">
      <div className="mx-auto flex w-full max-w-[70ch] flex-col gap-7">
        {messages.map((msg) => {
          if (msg.role === "user") {
            return (
              <div key={msg.id} className="flex justify-end">
                <div className="max-w-[85%] rounded-[8px] border border-[var(--border)] bg-[var(--surface-sunken)] px-3.5 py-2.5 text-[14.5px] leading-[1.55] whitespace-pre-wrap text-[var(--ink)]">
                  {msg.content}
                </div>
              </div>
            );
          }

          return (
            <article key={msg.id} className="group">
              {msg.toolSteps && msg.toolSteps.length > 0 ? (
                <ToolStepsLine steps={msg.toolSteps} />
              ) : null}

              {msg.content ? (
                <div className="text-[15px] leading-[1.68] text-[var(--ink)]">
                  <MarkdownBody content={msg.content} />
                  {msg.streaming ? <span className="cg-cursor" aria-hidden="true" /> : null}
                </div>
              ) : msg.streaming ? (
                <p className="font-mono text-[12px] text-[var(--ink-muted)]">
                  thinking<span className="cg-cursor" aria-hidden="true" />
                </p>
              ) : null}

              {!msg.streaming && (msg.content || msg.ragMeta) ? (
                <div className="mt-2.5 flex flex-wrap items-center gap-2">
                  {msg.ragMeta ? (
                    <button
                      type="button"
                      onClick={() => onInspectRag(msg.ragMeta!)}
                      className="inline-flex items-center gap-1.5 rounded-[4px] transition-opacity duration-150 hover:opacity-85 cursor-pointer"
                    >
                      <Tag tone={verdictTone(msg.ragMeta.verdict)}>
                        verdict · {msg.ragMeta.verdict}
                      </Tag>
                      {msg.ragMeta.used_web_fallback ? (
                        <Tag tone="neutral">web fallback</Tag>
                      ) : null}
                      <span className="font-mono text-[11px] text-[var(--ink-muted)] underline decoration-[var(--border-strong)] underline-offset-[2px]">
                        inspect
                      </span>
                    </button>
                  ) : null}

                  {msg.content ? (
                    <div className="opacity-0 transition-opacity duration-150 focus-within:opacity-100 group-hover:opacity-100">
                      <CopyButton value={msg.content} label="Copy response" />
                    </div>
                  ) : null}
                </div>
              ) : null}
            </article>
          );
        })}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
