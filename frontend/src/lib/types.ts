export interface PersistenceStatus {
  backend: string | null;
  ltm_enabled: boolean;
  error: string;
}

export interface McpServerStatus {
  server: string;
  transport: string;
  status: string;
  tool_names: string[];
  error: string;
}

export interface TracingStatus {
  enabled: boolean;
  project: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  persistence: PersistenceStatus;
  mcp_servers: McpServerStatus[];
  tracing: TracingStatus;
  startup_error: string;
}

export interface ThreadSummary {
  thread_id: string;
  title: string;
  updated_at: string;
}

export interface ContextInfo {
  has_summary: boolean;
  summary: string;
  message_count: number;
  estimated_tokens: number;
}

export interface ThreadMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ThreadMessagesResponse {
  thread_id: string;
  messages: ThreadMessage[];
  context: ContextInfo;
}

export interface DocumentRecord {
  source_name: string;
  source_type: string;
  item_count: number;
  chunk_count: number;
  created_at?: string | null;
}

export interface YouTubeNotesResponse {
  thread_id: string;
  video_id: string;
  url: string;
  duration_label: string;
  chunk_count: number;
  notes_markdown: string;
  indexed_for_qa: boolean;
  indexed_chunks: number;
}

export type NoteStyle = "detailed" | "exam_prep" | "executive";

export interface RagSource {
  source: string;
  source_type?: string;
  page?: number;
}

export interface RagMeta {
  answer?: string;
  verdict: "correct" | "ambiguous" | "incorrect" | "skipped" | string;
  used_web_fallback?: boolean;
  grounding?: string;
  useful?: boolean;
  sources?: RagSource[];
  trace_notes?: string[];
}

export interface PendingToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
}

export interface PendingApprovalPayload {
  pending_tool_calls: PendingToolCall[];
}

export interface PendingApprovalResponse {
  thread_id: string;
  pending: boolean;
  approval: PendingApprovalPayload | null;
}

export interface MemoryRecord {
  id: string;
  text: string;
  created_at: string;
}

export interface ToolSummary {
  name: string;
  description: string;
  source: string;
  requires_approval: boolean;
}

export interface StatusResponse {
  ok: boolean;
  message: string;
}

export interface ToolStep {
  name: string;
  status: "running" | "done";
}

export interface UiMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  ragMeta?: RagMeta | null;
  toolSteps?: ToolStep[];
  streaming?: boolean;
}

export type ChatEvent =
  | { type: "token"; data: string }
  | { type: "tool_start"; data: string }
  | { type: "tool_end"; data: string }
  | { type: "rag_meta"; data: RagMeta }
  | { type: "approval_required"; data: PendingApprovalPayload }
  | { type: "done"; data: { thread_id: string } }
  | { type: "error"; data: { message: string } };

export type InspectorTab = "verification" | "sources" | "memory" | "tools";
