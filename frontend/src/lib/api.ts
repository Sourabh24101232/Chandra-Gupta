import type {
  ChatEvent,
  DocumentRecord,
  HealthResponse,
  MemoryRecord,
  NoteStyle,
  PendingApprovalResponse,
  StatusResponse,
  ThreadMessagesResponse,
  ThreadSummary,
  ToolSummary,
  YouTubeNotesResponse,
} from "./types";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData
        ? {}
        : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string; message?: string };
      detail = errBody.detail || errBody.message || detail;
    } catch {
      // Keep status fallback if response body is not JSON.
    }
    throw new Error(detail);
  }

  return (await res.json()) as T;
}

export async function* streamSse(
  path: string,
  body: Record<string, unknown>,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent, void, unknown> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `Stream request failed (${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      detail = errBody.detail || detail;
    } catch {
      // Keep generic fallback.
    }
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";

      for (const block of blocks) {
        const lines = block.split("\n");
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6).trim();
          if (!raw) continue;
          try {
            yield JSON.parse(raw) as ChatEvent;
          } catch {
            // Skip malformed SSE frame without aborting the stream.
          }
        }
      }
    }

    const trailing = buffer.trim();
    if (trailing.startsWith("data: ")) {
      try {
        yield JSON.parse(trailing.slice(6).trim()) as ChatEvent;
      } catch {
        // Ignore incomplete final fragment.
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function fetchTools(): Promise<ToolSummary[]> {
  return requestJson<ToolSummary[]>("/tools");
}

export function fetchThreads(): Promise<ThreadSummary[]> {
  return requestJson<ThreadSummary[]>("/threads");
}

export function fetchThreadMessages(
  threadId: string,
): Promise<ThreadMessagesResponse> {
  return requestJson<ThreadMessagesResponse>(
    `/threads/${encodeURIComponent(threadId)}/messages`,
  );
}

export function deleteThread(threadId: string): Promise<StatusResponse> {
  return requestJson<StatusResponse>(
    `/threads/${encodeURIComponent(threadId)}`,
    { method: "DELETE" },
  );
}

export function fetchThreadDocuments(
  threadId: string,
): Promise<DocumentRecord[]> {
  return requestJson<DocumentRecord[]>(
    `/threads/${encodeURIComponent(threadId)}/documents`,
  );
}

export function uploadDocument(
  threadId: string,
  file: File,
): Promise<DocumentRecord> {
  const form = new FormData();
  form.append("thread_id", threadId);
  form.append("file", file);
  return requestJson<DocumentRecord>("/ingest/file", {
    method: "POST",
    body: form,
  });
}

export function ingestUrl(
  threadId: string,
  url: string,
): Promise<DocumentRecord> {
  return requestJson<DocumentRecord>("/ingest/url", {
    method: "POST",
    body: JSON.stringify({ thread_id: threadId, url }),
  });
}

export function generateYouTubeNotes(payload: {
  url: string;
  thread_id: string;
  style: NoteStyle;
  index_for_qa: boolean;
}): Promise<YouTubeNotesResponse> {
  return requestJson<YouTubeNotesResponse>("/youtube/notes", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchPendingApproval(
  threadId: string,
): Promise<PendingApprovalResponse> {
  return requestJson<PendingApprovalResponse>(
    `/approvals/${encodeURIComponent(threadId)}`,
  );
}

export function fetchMemories(userId: string): Promise<MemoryRecord[]> {
  return requestJson<MemoryRecord[]>(
    `/memories/${encodeURIComponent(userId)}`,
  );
}

export function deleteMemory(
  userId: string,
  memoryId: string,
): Promise<StatusResponse> {
  return requestJson<StatusResponse>(
    `/memories/${encodeURIComponent(userId)}/${encodeURIComponent(memoryId)}`,
    { method: "DELETE" },
  );
}
