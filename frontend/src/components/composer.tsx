"use client";

import { useRef, useState } from "react";
import { ArrowUp, Link2, Paperclip, Square, Video } from "lucide-react";
import { Button } from "./ui/button";
import { Input, Textarea } from "./ui/input";

export function Composer({
  streaming,
  disabled,
  onSend,
  onStop,
  onUploadFile,
  onOpenSources,
  onQuickUrl,
}: {
  streaming: boolean;
  disabled?: boolean;
  onSend: (text: string) => void;
  onStop: () => void;
  onUploadFile: (file: File) => void;
  onOpenSources: () => void;
  onQuickUrl: (url: string, mode: "url" | "youtube") => void;
}) {
  const [text, setText] = useState("");
  const [urlMode, setUrlMode] = useState<"url" | "youtube" | null>(null);
  const [urlValue, setUrlValue] = useState("");
  const fileRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const adjustHeight = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  };

  const submitMessage = () => {
    const cleaned = text.trim();
    if (!cleaned || disabled || streaming) return;
    onSend(cleaned);
    setText("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
  };

  const submitUrl = () => {
    const cleaned = urlValue.trim();
    if (!cleaned || !urlMode) return;
    onQuickUrl(cleaned, urlMode);
    setUrlValue("");
    setUrlMode(null);
  };

  return (
    <div className="mx-auto w-full max-w-[70ch]">
      {urlMode ? (
        <div className="mb-2 flex items-center gap-2 rounded-[7px] border border-[var(--border)] bg-[var(--surface)] px-2.5 py-2">
          <span className="shrink-0 font-mono text-[11px] text-[var(--ink-muted)]">
            {urlMode === "youtube" ? "YouTube URL" : "Web URL"}
          </span>
          <Input
            autoFocus
            value={urlValue}
            onChange={(e) => setUrlValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                submitUrl();
              } else if (e.key === "Escape") {
                setUrlMode(null);
              }
            }}
            placeholder={
              urlMode === "youtube"
                ? "https://www.youtube.com/watch?v=..."
                : "https://docs.example.com/..."
            }
            className="h-7 flex-1 border-transparent bg-transparent px-1 focus:border-transparent"
          />
          <Button variant="ghost" size="sm" onClick={() => setUrlMode(null)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            onClick={submitUrl}
            disabled={!urlValue.trim()}
          >
            {urlMode === "youtube" ? "Generate notes" : "Index"}
          </Button>
        </div>
      ) : null}

      <div className="rounded-[9px] border border-[var(--border)] bg-[var(--surface)] px-3.5 pt-2.5 pb-2 shadow-[0_1px_2px_rgba(0,0,0,0.03)] transition-colors duration-150 focus-within:border-[var(--border-strong)]">
        <Textarea
          ref={textareaRef}
          rows={1}
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            adjustHeight();
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submitMessage();
            }
          }}
          placeholder={
            disabled
              ? "Resolve the approval request above to continue..."
              : "Ask a question, query your sources, or paste a task..."
          }
          disabled={disabled}
          aria-label="Message input"
        />

        <div className="mt-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1">
            <input
              ref={fileRef}
              type="file"
              accept=".pdf,.txt,.md,.docx"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) {
                  onUploadFile(file);
                  onOpenSources();
                }
                e.target.value = "";
              }}
            />
            <Button
              variant="ghost"
              size="sm"
              disabled={disabled}
              onClick={() => fileRef.current?.click()}
              title="Attach .pdf, .txt, .md, or .docx"
            >
              <Paperclip className="h-3.5 w-3.5" strokeWidth={1.6} />
              <span className="hidden sm:inline">File</span>
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={disabled}
              onClick={() => setUrlMode(urlMode === "url" ? null : "url")}
              title="Index a public web URL"
            >
              <Link2 className="h-3.5 w-3.5" strokeWidth={1.6} />
              <span className="hidden sm:inline">URL</span>
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={disabled}
              onClick={() => setUrlMode(urlMode === "youtube" ? null : "youtube")}
              title="Generate structured notes from a YouTube video"
            >
              <Video className="h-3.5 w-3.5" strokeWidth={1.6} />
              <span className="hidden sm:inline">YouTube</span>
            </Button>
          </div>

          <div className="flex items-center gap-2">
            <span className="hidden font-mono text-[10.5px] text-[var(--ink-muted)] sm:inline">
              {streaming ? "streaming" : "enter to send"}
            </span>
            {streaming ? (
              <Button
                variant="secondary"
                size="icon"
                onClick={onStop}
                aria-label="Stop streaming"
                title="Stop streaming"
              >
                <Square className="h-3 w-3 fill-current" />
              </Button>
            ) : (
              <Button
                variant="primary"
                size="icon"
                onClick={submitMessage}
                disabled={disabled || !text.trim()}
                aria-label="Send message"
                title="Send message"
              >
                <ArrowUp className="h-4 w-4" strokeWidth={2} />
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
