"use client";

import { useState } from "react";
import { ShieldAlert } from "lucide-react";
import type { PendingApprovalPayload } from "@/lib/types";
import { Button } from "./ui/button";
import { Input } from "./ui/input";

export function ApprovalBar({
  approval,
  disabled,
  onDecision,
}: {
  approval: PendingApprovalPayload;
  disabled?: boolean;
  onDecision: (action: "approve" | "reject", reason: string) => void;
}) {
  const [reason, setReason] = useState("");
  const calls = approval.pending_tool_calls || [];

  return (
    <section
      aria-label="Approval required"
      className="mx-auto mb-3 w-full max-w-[70ch] rounded-[8px] border border-[var(--status-warn-border)] bg-[var(--status-warn-bg)] px-4 py-3.5"
    >
      <div className="flex items-start gap-2.5">
        <ShieldAlert
          className="mt-0.5 h-4 w-4 shrink-0 text-[var(--status-warn)]"
          strokeWidth={1.7}
        />
        <div className="min-w-0 flex-1 space-y-2.5">
          <div>
            <p className="text-[13.5px] font-medium text-[var(--status-warn)]">
              Review before executing
            </p>
            <p className="mt-0.5 text-[12.5px] text-[var(--ink-secondary)]">
              This action has a side effect and is paused until you approve or
              reject it.
            </p>
          </div>

          <div className="space-y-2">
            {calls.map((tc) => (
              <div
                key={tc.id}
                className="rounded-[6px] border border-[var(--status-warn-border)] bg-[var(--surface)] px-3 py-2"
              >
                <p className="font-mono text-[12px] font-medium text-[var(--ink)]">
                  {tc.name}
                </p>
                <pre className="mt-1.5 max-h-40 overflow-auto font-mono text-[11.5px] leading-[1.5] text-[var(--ink-secondary)]">
                  {JSON.stringify(tc.args, null, 2)}
                </pre>
              </div>
            ))}
          </div>

          <div className="flex flex-col gap-2 pt-0.5 sm:flex-row sm:items-center">
            <Input
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="Optional note or rejection reason..."
              aria-label="Rejection reason"
              disabled={disabled}
              className="flex-1"
            />
            <div className="flex items-center gap-2">
              <Button
                variant="secondary"
                size="sm"
                disabled={disabled}
                onClick={() => {
                  onDecision("reject", reason.trim());
                  setReason("");
                }}
              >
                Reject
              </Button>
              <Button
                variant="primary"
                size="sm"
                disabled={disabled}
                onClick={() => {
                  onDecision("approve", reason.trim());
                  setReason("");
                }}
              >
                Approve &amp; run
              </Button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
