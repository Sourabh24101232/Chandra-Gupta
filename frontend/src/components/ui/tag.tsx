import type { ReactNode } from "react";

export type TagTone = "neutral" | "ok" | "warn" | "error" | "accent";

const TONE_CLASSES: Record<TagTone, string> = {
  neutral:
    "bg-[var(--surface-sunken)] text-[var(--ink-secondary)] border-[var(--border)]",
  ok: "bg-[var(--status-ok-bg)] text-[var(--status-ok)] border-[var(--status-ok-border)]",
  warn: "bg-[var(--status-warn-bg)] text-[var(--status-warn)] border-[var(--status-warn-border)]",
  error:
    "bg-[var(--status-error-bg)] text-[var(--status-error)] border-[var(--status-error-border)]",
  accent:
    "bg-[var(--accent-subtle)] text-[var(--accent)] border-[var(--accent-border)]",
};

export function Tag({
  tone = "neutral",
  children,
  className = "",
}: {
  tone?: TagTone;
  children: ReactNode;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-[4px] border px-1.5 py-[2px] font-mono text-[11px] leading-[1.2] tracking-[0.01em] whitespace-nowrap ${TONE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}
