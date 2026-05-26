"use client";

import type { ChangeEvent, FormEvent } from "react";
import { useEffect, useMemo, useRef, useState, useCallback } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import ReactMarkdown from "react-markdown";
import {
  ArrowLeft,
  BrainCircuit,
  CheckCircle2,
  FileText,
  Loader2,
  MessageSquare,
  Pencil,
  Send,
  Settings2,
  Trash2,
  Upload,
  Clock,
  Plus,
  Menu,
  X,
  ChevronDown,
  ChevronUp,
  Sparkles,
  PanelRightOpen,
  PanelRightClose,
} from "lucide-react";
import { API_BASE_URL } from "@/lib/api-base-url";
import { getUserId } from "@/lib/identity";

// ─── Types ────────────────────────────────────────────────────────────────────

type Session = {
  session_id: string;
  user_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  doc_count: number;
  chunk_count: number;
};

type UploadSummary = {
  filename: string;
  parsed_blocks: number;
  chunk_count: number;
  dense_inserted: number;
  bm25_inserted: number;
};

type Source = Record<string, unknown>;

type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  icon?: "check";
};

// ─── Helpers ─────────────────────────────────────────────────────────────────

const exampleQuestions = [
  "Summarize the uploaded document",
  "What are the key facts?",
  "Find important details",
];

function readableSourceValue(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean")
    return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function formatSourceTitle(source: Source, index: number) {
  const candidates = [
    source.filename,
    source.file_name,
    source.document,
    source.source,
    source.source_file,
    source.path,
    source.page,
  ];
  const title = candidates
    .map(readableSourceValue)
    .find((c) => c.length > 0);
  return title ?? `Source ${index + 1}`;
}

function timeAgo(isoString: string): string {
  const diff = Date.now() - new Date(isoString).getTime();
  const minutes = Math.floor(diff / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return `${days}d ago`;
}

// ─── Main component ───────────────────────────────────────────────────────────

export default function PlaygroundPage() {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const chatContainerRef = useRef<HTMLDivElement>(null);

  // Identity & session
  const [userId, setUserId] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [sessionLoading, setSessionLoading] = useState(true);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [creatingNew, setCreatingNew] = useState(false);

  // File upload
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [uploadSummary, setUploadSummary] = useState<UploadSummary | null>(null);
  const [uploading, setUploading] = useState(false);

  // Chat
  const [asking, setAsking] = useState(false);
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "Upload your document(s), then ask a question. I'll find relevant answers with source references.",
    },
  ]);
  const [activeSources, setActiveSources] = useState<Source[]>([]);

  // UI state
  const [status, setStatus] = useState<"checking" | "online" | "offline">(
    "checking"
  );
  const [error, setError] = useState("");
  const [editingTitle, setEditingTitle] = useState(false);
  const [pendingTitle, setPendingTitle] = useState("");

  // Mobile-specific UI
  const [historyOpen, setHistoryOpen] = useState(false);
  const [uploadPanelOpen, setUploadPanelOpen] = useState(false);

  // ── Derived ────────────────────────────────────────────────────────────────

  const canUpload = Boolean(
    selectedFiles.length > 0 && userId && sessionId && session
  );
  const canAsk = Boolean(query.trim() && userId && sessionId && session);

  // ── Auto-scroll chat ──────────────────────────────────────────────────────

  const scrollToBottom = useCallback(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages, asking, scrollToBottom]);

  // ── Bootstrap: read user_id + session_id from URL ─────────────────────────

  useEffect(() => {
    const uid = getUserId();
    const params = new URLSearchParams(window.location.search);
    const sid = params.get("session_id")?.trim() ?? "";

    if (!uid || !sid) {
      router.replace("/");
      return;
    }

    setUserId(uid);
    setSessionId(sid);
  }, [router]);

  // ── Load session metadata + chat history ──────────────────────────────────

  useEffect(() => {
    if (!userId || !sessionId) return;

    setSessionLoading(true);

    const sessionP = fetch(
      `${API_BASE_URL}/sessions/${sessionId}?user_id=${encodeURIComponent(userId)}`
    ).then((r) => {
      if (!r.ok) throw new Error("Session not found");
      return r.json() as Promise<Session>;
    });

    const historyP = fetch(
      `${API_BASE_URL}/sessions/${sessionId}/history?user_id=${encodeURIComponent(userId)}`
    )
      .then((r) => r.json())
      .catch(() => ({ history: [] }));

    const sessionsListP = fetch(
      `${API_BASE_URL}/sessions?user_id=${encodeURIComponent(userId)}`
    )
      .then((r) => r.json())
      .catch(() => []);

    Promise.all([sessionP, historyP, sessionsListP])
      .then(([sess, histData, sessList]) => {
        setSession(sess);
        setPendingTitle(sess.title);
        setSessions(Array.isArray(sessList) ? sessList : []);

        const history: Array<{ role: string; content: string }> =
          histData.history ?? [];

        if (history.length > 0) {
          const restored: ChatMessage[] = history.map((m, i) => ({
            id: `history-${i}`,
            role: m.role === "user" ? "user" : "assistant",
            content: m.content,
          }));
          setMessages([
            {
              id: "welcome",
              role: "assistant",
              content: `Welcome back! Resumed session "${sess.title}". Your previous conversation is shown below.`,
            },
            ...restored,
          ]);
        }
      })
      .catch(() => {
        router.replace("/");
      })
      .finally(() => {
        setSessionLoading(false);
      });
  }, [userId, sessionId, router]);

  // ── API health check ───────────────────────────────────────────────────────

  useEffect(() => {
    let active = true;

    fetch(`${API_BASE_URL}/health`, { cache: "no-store" })
      .then((r) => {
        if (active) setStatus(r.ok ? "online" : "offline");
      })
      .catch(() => {
        if (active) setStatus("offline");
      });

    return () => {
      active = false;
    };
  }, []);

  // ── Close history drawer on escape ─────────────────────────────────────────

  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape" && historyOpen) setHistoryOpen(false);
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [historyOpen]);

  // ── Handlers ───────────────────────────────────────────────────────────────

  async function handleDeleteChat(e: React.MouseEvent, targetSessionId: string) {
    e.preventDefault();
    e.stopPropagation();

    if (!window.confirm("Are you sure you want to delete this session?")) {
      return;
    }

    try {
      const res = await fetch(`${API_BASE_URL}/sessions/${targetSessionId}?user_id=${encodeURIComponent(userId)}`, {
        method: "DELETE",
      });

      if (res.ok) {
        setSessions((prev) => prev.filter((s) => s.session_id !== targetSessionId));

        if (targetSessionId === sessionId) {
          router.replace("/");
        }
      } else {
        const data = await res.json();
        throw new Error(data?.detail || "Delete failed");
      }
    } catch (err) {
      alert(err instanceof Error ? err.message : "Failed to delete session.");
    }
  }

  async function handleNewChat() {
    if (!userId) return;
    setCreatingNew(true);
    try {
      const res = await fetch(`${API_BASE_URL}/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, title: "Untitled Session" }),
      });
      if (res.ok) {
        const data = await res.json();
        const params = new URLSearchParams({
          user_id: userId,
          session_id: data.session_id,
        });
        window.location.href = `/playground?${params.toString()}`;
      }
    } finally {
      setCreatingNew(false);
    }
  }

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    if (e.target.files) {
      setSelectedFiles(Array.from(e.target.files));
    }
    setError("");
  }

  async function handleUpload() {
    if (!canUpload || selectedFiles.length === 0) return;

    setUploading(true);
    setError("");

    const formData = new FormData();
    selectedFiles.forEach((file) => {
      formData.append("files", file);
    });
    formData.append("user_id", userId);
    formData.append("session_id", sessionId);

    try {
      const res = await fetch(`${API_BASE_URL}/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();

      if (!res.ok) throw new Error(data?.detail ?? "Upload failed.");

      const responses = Array.isArray(data) ? data : [data];

      if (responses.length > 0) {
        setUploadSummary(responses[responses.length - 1]);
      }

      const updatedSession = await fetch(
        `${API_BASE_URL}/sessions/${sessionId}?user_id=${encodeURIComponent(userId)}`
      ).then((r) => {
        if (!r.ok) throw new Error("Failed to update session stats.");
        return r.json();
      });
      setSession(updatedSession);

      const newMessages: ChatMessage[] = responses.map((d: any) => ({
        id: crypto.randomUUID(),
        role: "assistant",
        content: `**${d.filename}** has been indexed and is ready for questions.`,
        icon: "check",
      }));

      setMessages((cur) => [...cur, ...newMessages]);
      setSelectedFiles([]);
      setUploadPanelOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();

    const trimmed = query.trim();
    if (!trimmed || !canAsk) return;

    setMessages((cur) => [
      ...cur,
      { id: crypto.randomUUID(), role: "user", content: trimmed },
    ]);
    setQuery("");
    setAsking(true);
    setError("");

    try {
      const res = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: trimmed,
          user_id: userId,
          session_id: sessionId,
        }),
      });
      const data = await res.json();

      if (!res.ok) throw new Error(data?.detail ?? "Chat request failed.");

      const sources = Array.isArray(data.sources) ? data.sources : [];
      setActiveSources(sources);

      setMessages((cur) => [
        ...cur,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: data.answer ?? "No answer returned.",
          sources,
        },
      ]);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Chat request failed.";
      setError(message);
      setMessages((cur) => [
        ...cur,
        { id: crypto.randomUUID(), role: "assistant", content: message },
      ]);
    } finally {
      setAsking(false);
    }
  }

  function resetConversation() {
    setMessages([
      {
        id: "welcome",
        role: "assistant",
        content:
          "Conversation cleared. Your indexed documents are still available — ask a question.",
      },
    ]);
    setActiveSources([]);
    setError("");
  }

  async function saveTitle() {
    const title = pendingTitle.trim();
    if (!title || title === session?.title) {
      setEditingTitle(false);
      return;
    }

    try {
      const res = await fetch(`${API_BASE_URL}/sessions/${sessionId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, title }),
      });
      if (res.ok) {
        const updated = await res.json();
        setSession(updated);
      }
    } catch {
      setPendingTitle(session?.title ?? "");
    } finally {
      setEditingTitle(false);
    }
  }

  // ── Loading state ──────────────────────────────────────────────────────────

  if (sessionLoading) {
    return (
      <div className="pg-loading">
        <div className="pg-loading-inner">
          <div className="pg-loading-spinner">
            <Loader2 className="pg-icon-lg pg-spin" />
          </div>
          <p className="pg-loading-text">Loading session…</p>
        </div>
      </div>
    );
  }

  // ── Render ──────────────────────────────────────────────────────────────────

  return (
    <main className="pg-main">
      {/* ─── Header ─── */}
      <header className="pg-header">
        <div className="pg-header-inner">
          <div className="pg-header-left">
            <Link href="/" aria-label="Back to landing page" className="pg-back-btn">
              <ArrowLeft className="pg-icon-sm" />
            </Link>
            <span className="pg-logo-icon">
              <BrainCircuit className="pg-icon-md" />
            </span>
            <div className="pg-header-title-group">
              <div className="pg-header-brand">Nexus AI</div>
              <div className="pg-header-session-name">
                {session?.title ?? "RAG Playground"}
              </div>
            </div>
          </div>

          <div className="pg-header-right">
            <div className="pg-status-badge">
              <span
                className={`pg-status-dot ${
                  status === "online"
                    ? "pg-status-online"
                    : status === "offline"
                      ? "pg-status-offline"
                      : "pg-status-checking"
                }`}
              />
              <span className="pg-status-text-hide-mobile">API</span> {status}
            </div>

            {/* Mobile: Upload toggle */}
            <button
              type="button"
              onClick={() => setUploadPanelOpen(!uploadPanelOpen)}
              className="pg-mobile-toggle pg-upload-toggle"
              aria-label="Toggle upload panel"
            >
              <Upload className="pg-icon-sm" />
            </button>

            {/* Mobile: History toggle */}
            <button
              type="button"
              onClick={() => setHistoryOpen(!historyOpen)}
              className="pg-mobile-toggle pg-history-toggle"
              aria-label="Toggle chat history"
            >
              {historyOpen ? <PanelRightClose className="pg-icon-sm" /> : <PanelRightOpen className="pg-icon-sm" />}
            </button>
          </div>
        </div>
      </header>

      {/* ─── Mobile upload panel (collapsible) ─── */}
      <div className={`pg-mobile-upload-panel ${uploadPanelOpen ? "pg-mobile-upload-panel--open" : ""}`}>
        <div className="pg-mobile-upload-inner">
          <div className="pg-upload-section-header">
            <div className="pg-upload-section-title">
              <Upload className="pg-icon-sm" />
              <span>Upload Documents</span>
            </div>
            <button type="button" onClick={() => setUploadPanelOpen(false)} className="pg-close-btn-sm">
              <X className="pg-icon-sm" />
            </button>
          </div>

          <div className="pg-upload-compact">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="pg-upload-drop-compact"
            >
              <Upload className="pg-icon-sm" />
              <span>
                {selectedFiles.length > 0
                  ? `${selectedFiles.length} file(s) selected`
                  : "Choose files"}
              </span>
            </button>
            <button
              type="button"
              onClick={handleUpload}
              disabled={!canUpload || uploading}
              className="pg-upload-btn-compact"
            >
              {uploading ? <Loader2 className="pg-icon-sm pg-spin" /> : <Upload className="pg-icon-sm" />}
              {uploading ? "Indexing…" : "Upload"}
            </button>
          </div>

          {session && (
            <div className="pg-doc-stat-inline">
              <FileText className="pg-icon-xs" />
              <span>{session.doc_count} document{session.doc_count !== 1 ? "s" : ""} indexed</span>
            </div>
          )}
        </div>
      </div>

      {/* ─── Layout ─── */}
      <div className="pg-layout">
        {/* ─── Left sidebar: Setup (desktop only) ─── */}
        <aside className="pg-sidebar-left">
          <div className="pg-panel-header">
            <div className="pg-panel-header-left">
              <Settings2 className="pg-icon-sm pg-icon-muted" />
              <h2 className="pg-panel-title">Setup</h2>
            </div>
            <Link href="/" className="pg-link-pill">
              All sessions
            </Link>
          </div>

          <div className="pg-sidebar-content">
            {/* Session title */}
            <div className="pg-field">
              <div className="pg-field-label">Session</div>
              {editingTitle ? (
                <div className="pg-title-edit">
                  <input
                    autoFocus
                    value={pendingTitle}
                    onChange={(e) => setPendingTitle(e.target.value)}
                    onBlur={saveTitle}
                    onKeyDown={(e) => e.key === "Enter" && saveTitle()}
                    className="pg-title-input"
                  />
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => setEditingTitle(true)}
                  className="pg-title-display"
                >
                  <span className="pg-truncate">{session?.title}</span>
                  <Pencil className="pg-icon-xs pg-icon-faint" />
                </button>
              )}
            </div>

            {/* Documents count — clean display */}
            <div className="pg-stat-card">
              <div className="pg-stat-card-value">{session?.doc_count ?? 0}</div>
              <div className="pg-stat-card-label">Documents indexed</div>
            </div>

            {/* Upload area */}
            <div className="pg-field">
              <div className="pg-field-label">Upload documents</div>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="pg-upload-drop"
              >
                <span className="pg-upload-icon-wrap">
                  <Upload className="pg-icon-md" />
                </span>
                <span className="pg-upload-label">
                  {selectedFiles.length > 0
                    ? `${selectedFiles.length} file(s) selected`
                    : "Choose files"}
                </span>
                <span className="pg-upload-hint">
                  PDFs, Office, CSV, text, images
                </span>
              </button>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                onChange={handleFileChange}
                className="pg-hidden"
              />
            </div>

            <button
              type="button"
              onClick={handleUpload}
              disabled={!canUpload || uploading}
              className="pg-upload-btn"
            >
              {uploading ? (
                <Loader2 className="pg-icon-sm pg-spin" />
              ) : (
                <Upload className="pg-icon-sm" />
              )}
              {uploading ? "Indexing…" : "Upload and index"}
            </button>

            {uploadSummary && (
              <div className="pg-upload-success">
                <div className="pg-upload-success-header">
                  <CheckCircle2 className="pg-icon-sm" />
                  <span>Successfully indexed</span>
                </div>
                <span className="pg-upload-success-filename">{uploadSummary.filename}</span>
              </div>
            )}
          </div>
        </aside>

        {/* ─── Center: Chat ─── */}
        <section className="pg-chat-section">
          <div className="pg-chat-header">
            <div className="pg-chat-header-left">
              <MessageSquare className="pg-icon-sm pg-icon-accent" />
              <h1 className="pg-panel-title">Chat</h1>
            </div>
            <button
              type="button"
              onClick={resetConversation}
              className="pg-clear-btn"
            >
              <Trash2 className="pg-icon-xs" />
              Clear
            </button>
          </div>

          <div className="pg-chat-messages" ref={chatContainerRef}>
            {messages.map((message) => (
              <div
                key={message.id}
                className={`pg-message-row ${
                  message.role === "user" ? "pg-message-row--user" : "pg-message-row--assistant"
                }`}
              >
                {message.role === "assistant" && (
                  <div className="pg-avatar pg-avatar--ai">
                    <Sparkles className="pg-icon-xs" />
                  </div>
                )}
                <div
                  className={`pg-message-bubble ${
                    message.role === "user"
                      ? "pg-message-bubble--user"
                      : "pg-message-bubble--assistant"
                  }`}
                >
                  <div style={{ display: "flex", alignItems: "flex-start", gap: "8px" }}>
                    {message.icon === "check" && (
                      <CheckCircle2 className="pg-icon-md pg-icon-accent" style={{ marginTop: "2px" }} />
                    )}
                    <div style={{ flex: 1 }}>
                      <ReactMarkdown
                        components={{
                          p: ({ node, ...props }) => <p className="pg-message-text" {...props} />
                        }}
                      >
                        {message.content}
                      </ReactMarkdown>
                    </div>
                  </div>
                  {message.sources?.length ? (
                    <div className="pg-source-tags">
                      {message.sources.slice(0, 4).map((source, index) => (
                        <span
                          key={`${message.id}-${index}`}
                          className="pg-source-tag"
                        >
                          <FileText className="pg-icon-xxs" />
                          {formatSourceTitle(source, index)}
                        </span>
                      ))}
                    </div>
                  ) : null}
                </div>
              </div>
            ))}

            {asking && (
              <div className="pg-message-row pg-message-row--assistant">
                <div className="pg-avatar pg-avatar--ai">
                  <Sparkles className="pg-icon-xs" />
                </div>
                <div className="pg-thinking-bubble">
                  <div className="pg-thinking-dots">
                    <span></span><span></span><span></span>
                  </div>
                  <span className="pg-thinking-text">Thinking…</span>
                </div>
              </div>
            )}

            <div ref={chatEndRef} />
          </div>

          <div className="pg-chat-input-area">
            {error && (
              <div className="pg-error-bar">
                {error}
              </div>
            )}

            <div className="pg-suggestions">
              {exampleQuestions.map((question) => (
                <button
                  key={question}
                  type="button"
                  onClick={() => setQuery(question)}
                  className="pg-suggestion-chip"
                >
                  {question}
                </button>
              ))}
            </div>

            <form onSubmit={handleAsk} className="pg-chat-form">
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a question about your documents…"
                className="pg-chat-input"
              />
              <button
                type="submit"
                disabled={!canAsk || asking}
                className="pg-send-btn"
              >
                {asking ? (
                  <Loader2 className="pg-icon-sm pg-spin" />
                ) : (
                  <Send className="pg-icon-sm" />
                )}
                <span className="pg-send-text">Send</span>
              </button>
            </form>
          </div>
        </section>

        {/* ─── Right sidebar: History (desktop) ─── */}
        <aside className="pg-sidebar-right">
          <div className="pg-panel-header">
            <div className="pg-panel-header-left">
              <Clock className="pg-icon-sm pg-icon-accent" />
              <h2 className="pg-panel-title">History</h2>
            </div>
            <button
              type="button"
              onClick={handleNewChat}
              disabled={creatingNew}
              className="pg-new-chat-btn"
            >
              {creatingNew ? (
                <Loader2 className="pg-icon-xs pg-spin" />
              ) : (
                <Plus className="pg-icon-xs" />
              )}
              New
            </button>
          </div>

          <div className="pg-history-list">
            {sessions.length > 0 ? (
              <div className="pg-history-items">
                {sessions.map((sess) => {
                  const isActive = sess.session_id === sessionId;
                  return (
                    <Link
                      key={sess.session_id}
                      href={`/playground?user_id=${encodeURIComponent(userId)}&session_id=${encodeURIComponent(sess.session_id)}`}
                      className={`pg-history-item ${isActive ? "pg-history-item--active" : ""}`}
                    >
                      <div className="pg-history-item-top">
                        <div className="pg-history-item-title-row">
                          <MessageSquare
                            className={`pg-icon-sm ${isActive ? "pg-icon-accent" : "pg-icon-muted"}`}
                          />
                          <h3 className="pg-history-item-title">
                            {sess.title || "Untitled Session"}
                          </h3>
                        </div>
                        <button
                          type="button"
                          onClick={(e) => handleDeleteChat(e, sess.session_id)}
                          className="pg-history-delete-btn"
                          aria-label="Delete session"
                        >
                          <Trash2 className="pg-icon-xs" />
                        </button>
                      </div>
                      <div className="pg-history-item-meta">
                        <span className="pg-history-meta-item">
                          <FileText className="pg-icon-xxs" />
                          {sess.doc_count} doc{sess.doc_count !== 1 ? "s" : ""}
                        </span>
                        <span className="pg-history-meta-item">
                          <Clock className="pg-icon-xxs" />
                          {timeAgo(sess.updated_at)}
                        </span>
                      </div>
                    </Link>
                  );
                })}
              </div>
            ) : (
              <div className="pg-empty-state">
                <MessageSquare className="pg-icon-lg pg-icon-faint" />
                <p>No sessions yet</p>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* ─── Mobile History Drawer (overlay) ─── */}
      {historyOpen && (
        <div className="pg-drawer-overlay" onClick={() => setHistoryOpen(false)} />
      )}
      <div className={`pg-drawer ${historyOpen ? "pg-drawer--open" : ""}`}>
        <div className="pg-drawer-header">
          <div className="pg-panel-header-left">
            <Clock className="pg-icon-sm pg-icon-accent" />
            <h2 className="pg-panel-title">Chat History</h2>
          </div>
          <button type="button" onClick={() => setHistoryOpen(false)} className="pg-close-btn-sm">
            <X className="pg-icon-sm" />
          </button>
        </div>

        <div className="pg-drawer-actions">
          <button
            type="button"
            onClick={handleNewChat}
            disabled={creatingNew}
            className="pg-new-chat-btn-full"
          >
            {creatingNew ? (
              <Loader2 className="pg-icon-sm pg-spin" />
            ) : (
              <Plus className="pg-icon-sm" />
            )}
            New Chat
          </button>
        </div>

        <div className="pg-drawer-list">
          {sessions.length > 0 ? (
            sessions.map((sess) => {
              const isActive = sess.session_id === sessionId;
              return (
                <Link
                  key={sess.session_id}
                  href={`/playground?user_id=${encodeURIComponent(userId)}&session_id=${encodeURIComponent(sess.session_id)}`}
                  onClick={() => setHistoryOpen(false)}
                  className={`pg-drawer-item ${isActive ? "pg-drawer-item--active" : ""}`}
                >
                  <div className="pg-drawer-item-top">
                    <MessageSquare className={`pg-icon-sm ${isActive ? "pg-icon-accent" : "pg-icon-muted"}`} />
                    <h3 className="pg-drawer-item-title">
                      {sess.title || "Untitled Session"}
                    </h3>
                  </div>
                  <div className="pg-drawer-item-meta">
                    <span><FileText className="pg-icon-xxs" /> {sess.doc_count} doc{sess.doc_count !== 1 ? "s" : ""}</span>
                    <span><Clock className="pg-icon-xxs" /> {timeAgo(sess.updated_at)}</span>
                  </div>
                  {isActive && <span className="pg-drawer-active-badge">Current</span>}
                </Link>
              );
            })
          ) : (
            <div className="pg-empty-state">
              <MessageSquare className="pg-icon-lg pg-icon-faint" />
              <p>No sessions yet</p>
            </div>
          )}
        </div>
      </div>
    </main>
  );
}