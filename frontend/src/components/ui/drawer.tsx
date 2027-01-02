"use client";

import { useEffect, type ReactNode } from "react";

export function OverlayBackdrop({
  open,
  onClose,
  children,
  side = "left",
}: {
  open: boolean;
  onClose: () => void;
  children: ReactNode;
  side?: "left" | "right";
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true">
      <div
        className="absolute inset-0 bg-black/30 transition-opacity duration-150"
        onClick={onClose}
        aria-hidden="true"
      />
      <div
        className={`absolute top-0 bottom-0 z-50 flex flex-col bg-[var(--rail)] shadow-lg transition-transform duration-150 ${
          side === "left"
            ? "left-0 w-[272px] max-w-[85vw] border-r border-[var(--border)]"
            : "right-0 w-[340px] max-w-[92vw] border-l border-[var(--border)]"
        }`}
      >
        {children}
      </div>
    </div>
  );
}
