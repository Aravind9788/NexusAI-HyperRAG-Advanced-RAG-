"use client";

import type { FormEvent } from "react";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { motion, AnimatePresence } from "framer-motion";
import {
  ArrowRight,
  BrainCircuit,
  Calculator,
  CheckCircle2,
  Clock,
  DatabaseZap,
  FileSearch,
  FileText,
  Layers3,
  Loader2,
  MessageSquare,
  Plus,
  Search,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { API_BASE_URL } from "@/lib/api-base-url";
import { getUserId } from "@/lib/identity";

type Session = {
  session_id: string;
  user_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  doc_count: number;
  chunk_count: number;
};

const metrics = [
  { value: "25+", label: "Supported file types" },
  { value: "25 MB", label: "Upload limit" },
  { value: "Hybrid", label: "Dense + BM25 retrieval" },
];

const capabilities = [
  {
    title: "Reliable ingestion",
    description:
      "Upload PDFs, office files, spreadsheets, text, web files, and images into one session-aware pipeline.",
    icon: Upload,
  },
  {
    title: "Hybrid retrieval",
    description:
      "Use dense search, BM25, query rewriting, and reranking to improve recall before generation.",
    icon: DatabaseZap,
  },
  {
    title: "Grounded answers",
    description:
      "Generate answers from retrieved context and inspect source payloads in the playground.",
    icon: ShieldCheck,
  },
  {
    title: "Math-aware reasoning",
    description:
      "Detect numeric questions and compute against document context before returning the final answer.",
    icon: Calculator,
  },
];

const workflow = [
  { label: "Upload", icon: Upload },
  { label: "Parse", icon: FileText },
  { label: "Index", icon: Layers3 },
  { label: "Retrieve", icon: Search },
  { label: "Answer", icon: MessageSquare },
];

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

// ─────────────────────────────────────────────────────────────────────────────
// Launch Dialog — Session picker + new session creation
// ─────────────────────────────────────────────────────────────────────────────
function LaunchDialog({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const router = useRouter();
  const [step, setStep] = useState<"loading" | "picker" | "new">("loading");
  const [sessions, setSessions] = useState<Session[]>([]);
  const [newTitle, setNewTitle] = useState("");
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open) return;

    setStep("loading");
    setError("");

    const userId = getUserId();

    fetch(`${API_BASE_URL}/sessions?user_id=${encodeURIComponent(userId)}`)
      .then((r) => r.json())
      .then((data: Session[]) => {
        setSessions(Array.isArray(data) ? data : []);
        setStep(data.length > 0 ? "picker" : "new");
      })
      .catch(() => {
        setSessions([]);
        setStep("new");
      });
  }, [open]);

  async function handleNewSession(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();

    const title = newTitle.trim() || "Untitled Session";
    const userId = getUserId();

    setCreating(true);
    setError("");

    try {
      const res = await fetch(`${API_BASE_URL}/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, title }),
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data?.detail ?? "Failed to create session.");
      }

      const params = new URLSearchParams({
        user_id: userId,
        session_id: data.session_id,
      });

      router.push(`/playground?${params.toString()}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create session.");
    } finally {
      setCreating(false);
    }
  }

  function resumeSession(session: Session) {
    const userId = getUserId();
    const params = new URLSearchParams({
      user_id: userId,
      session_id: session.session_id,
    });
    router.push(`/playground?${params.toString()}`);
  }

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-[80] flex items-center justify-center bg-slate-950/75 px-4 backdrop-blur-sm">
      <div className="w-full max-w-md overflow-hidden rounded-2xl border border-white/20 bg-white shadow-2xl shadow-slate-950/30">
        {/* Header */}
        <div className="bg-[#101624] px-6 py-5 text-white">
          <div className="mb-3 grid size-11 place-items-center rounded-xl bg-cyan-200 text-slate-950">
            <BrainCircuit className="size-5" />
          </div>
          <h2 className="text-xl font-semibold">
            {step === "picker" ? "Your workspaces" : "New workspace"}
          </h2>
          <p className="mt-2 text-sm leading-6 text-slate-300">
            {step === "picker"
              ? "Resume a session or start a new one."
              : "Give your session a name, then upload documents and start asking questions."}
          </p>
        </div>

        <div className="p-6">
          <div className="mb-5 flex items-center justify-between">
            {step === "picker" && (
              <span className="text-sm text-slate-500">
                {sessions.length} session{sessions.length !== 1 ? "s" : ""}
              </span>
            )}
            <button
              type="button"
              onClick={onClose}
              className="ml-auto rounded-lg border border-slate-200 px-3 py-1.5 text-sm text-slate-600 transition hover:bg-slate-50"
            >
              Close
            </button>
          </div>

          {/* Loading */}
          {step === "loading" && (
            <div className="flex items-center justify-center py-8">
              <Loader2 className="size-6 animate-spin text-slate-400" />
            </div>
          )}

          {/* Session picker */}
          {step === "picker" && (
            <div className="space-y-3">
              {sessions.map((session) => (
                <button
                  key={session.session_id}
                  type="button"
                  onClick={() => resumeSession(session)}
                  className="w-full rounded-xl border border-slate-200 bg-white p-4 text-left transition hover:border-cyan-400 hover:bg-cyan-50"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm font-semibold text-slate-800">
                        {session.title}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
                        <span className="flex items-center gap-1">
                          <FileText className="size-3" />
                          {session.doc_count} doc{session.doc_count !== 1 ? "s" : ""}
                        </span>
                        <span className="flex items-center gap-1">
                          <Layers3 className="size-3" />
                          {session.chunk_count} chunks
                        </span>
                        <span className="flex items-center gap-1">
                          <Clock className="size-3" />
                          {timeAgo(session.updated_at)}
                        </span>
                      </div>
                    </div>
                    <ArrowRight className="mt-0.5 size-4 shrink-0 text-slate-400" />
                  </div>
                </button>
              ))}

              <button
                type="button"
                onClick={() => setStep("new")}
                className="flex w-full items-center justify-center gap-2 rounded-xl border border-dashed border-slate-300 bg-slate-50 p-4 text-sm font-medium text-slate-600 transition hover:border-cyan-400 hover:bg-cyan-50 hover:text-cyan-700"
              >
                <Plus className="size-4" />
                New session
              </button>
            </div>
          )}

          {/* New session form */}
          {step === "new" && (
            <form onSubmit={handleNewSession} className="space-y-4">
              {error && (
                <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800">
                  {error}
                </div>
              )}

              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">
                  Session name{" "}
                  <span className="font-normal text-slate-400">(optional)</span>
                </span>
                <input
                  autoFocus
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                  placeholder="e.g. Q4 Report Analysis"
                  className="h-11 w-full rounded-lg border border-slate-300 px-3 text-sm outline-none transition placeholder:text-slate-400 focus:border-cyan-600 focus:ring-3 focus:ring-cyan-600/15"
                />
              </label>

              <button
                type="submit"
                disabled={creating}
                className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-slate-950 px-4 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:pointer-events-none disabled:opacity-45"
              >
                {creating ? (
                  <Loader2 className="size-4 animate-spin" />
                ) : (
                  <ArrowRight className="size-4" />
                )}
                {creating ? "Creating..." : "Enter playground"}
              </button>

              {sessions.length > 0 && (
                <button
                  type="button"
                  onClick={() => setStep("picker")}
                  className="w-full text-center text-sm text-slate-500 underline-offset-2 hover:underline"
                >
                  ← Back to sessions
                </button>
              )}
            </form>
          )}
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Product preview (decorative, unchanged)
// ─────────────────────────────────────────────────────────────────────────────
function ProductPreview() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 24 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.65, delay: 0.1 }}
      className="relative mx-auto w-full max-w-2xl lg:max-w-none"
    >
      <div className="rounded-2xl border border-white/14 bg-white/10 p-2 shadow-2xl shadow-black/40 backdrop-blur">
        <div className="overflow-hidden rounded-xl border border-white/10 bg-[#0d1320]">
          <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
            <div className="flex items-center gap-2">
              <span className="size-2 rounded-full bg-rose-400" />
              <span className="size-2 rounded-full bg-amber-300" />
              <span className="size-2 rounded-full bg-emerald-300" />
            </div>
            <span className="rounded-md border border-cyan-200/20 bg-cyan-200/10 px-2 py-1 text-[11px] font-medium text-cyan-100">
              RAG playground
            </span>
          </div>

          <div className="grid min-h-[430px] grid-cols-1 lg:grid-cols-[220px_1fr]">
            <aside className="border-b border-white/10 bg-white/[0.03] p-4 lg:border-b-0 lg:border-r">
              <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-white">
                <Upload className="size-4 text-cyan-200" />
                Document setup
              </div>
              <div className="rounded-lg border border-dashed border-white/18 bg-black/20 p-4 text-center">
                <FileSearch className="mx-auto mb-3 size-6 text-cyan-200" />
                <p className="text-sm font-medium text-white">annual-report.pdf</p>
                <p className="mt-1 text-xs text-slate-400">indexed for grounded chat</p>
              </div>
              <div className="mt-4 grid grid-cols-2 gap-2">
                {[
                  ["Blocks", "1,284"],
                  ["Chunks", "342"],
                  ["Dense", "342"],
                  ["BM25", "342"],
                ].map(([label, value]) => (
                  <div
                    key={label}
                    className="rounded-md border border-white/10 bg-white/[0.04] p-3"
                  >
                    <div className="text-sm font-semibold text-white">{value}</div>
                    <div className="mt-1 text-[11px] text-slate-500">{label}</div>
                  </div>
                ))}
              </div>
            </aside>

            <section className="flex flex-col">
              <div className="border-b border-white/10 p-4">
                <div className="rounded-lg border border-white/10 bg-white/[0.05] p-4">
                  <div className="mb-2 flex items-center gap-2 text-sm font-medium text-white">
                    <MessageSquare className="size-4 text-emerald-200" />
                    Ask the indexed document
                  </div>
                  <p className="text-sm leading-6 text-slate-300">
                    What are the key findings and which sources support them?
                  </p>
                </div>
              </div>

              <div className="grid gap-3 p-4 sm:grid-cols-2">
                <div className="rounded-lg border border-white/10 bg-white/[0.04] p-4">
                  <div className="mb-3 flex items-center gap-2 text-sm font-medium text-white">
                    <Search className="size-4 text-cyan-200" />
                    Retrieval trace
                  </div>
                  {["query rewrite", "dense search", "bm25 match", "rerank"].map(
                    (step, index) => (
                      <div key={step} className="mb-3 last:mb-0">
                        <div className="mb-1 flex justify-between text-[11px] text-slate-500">
                          <span>{step}</span>
                          <span>{82 + index * 4}%</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-slate-800">
                          <motion.div
                            initial={{ width: "20%" }}
                            animate={{ width: `${62 + index * 9}%` }}
                            transition={{ duration: 1, delay: index * 0.08 }}
                            className="h-full rounded-full bg-cyan-300"
                          />
                        </div>
                      </div>
                    )
                  )}
                </div>

                <div className="rounded-lg border border-emerald-300/20 bg-emerald-300/10 p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]">
                  <div className="mb-3 flex items-center gap-2 text-sm font-medium text-emerald-50">
                    <CheckCircle2 className="size-4" />
                    Grounded response
                  </div>
                  <p className="text-sm leading-6 text-emerald-50/80">
                    The answer is generated only after retrieving relevant document
                    chunks and source metadata for review.
                  </p>
                  <div className="mt-4 flex flex-wrap gap-2">
                    {["source 1", "source 2", "confidence high"].map((tag) => (
                      <span
                        key={tag}
                        className="rounded-md bg-white/10 px-2 py-1 text-xs text-emerald-50"
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </section>
          </div>
        </div>
      </div>
    </motion.div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Home page
// ─────────────────────────────────────────────────────────────────────────────
export default function Home() {
  const [dialogOpen, setDialogOpen] = useState(false);

  return (
    <main className="min-h-screen bg-[#f6f8fb] text-slate-950">
      <AnimatePresence>
        {dialogOpen && (
          <LaunchDialog
            open={dialogOpen}
            onClose={() => setDialogOpen(false)}
          />
        )}
      </AnimatePresence>

      {/* Header */}
      <header className="sticky top-0 z-50 border-b border-slate-200 bg-white/88 shadow-sm shadow-slate-950/[0.03] backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-5 px-4 py-3 sm:px-6 lg:px-8">
          <Link href="/" className="flex min-w-0 items-center gap-3">
            <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-slate-950 text-cyan-200">
              <BrainCircuit className="size-5" />
            </span>
            <span className="truncate text-base font-semibold">Nexus AI</span>
          </Link>

          <div className="flex shrink-0 items-center gap-4 md:gap-6">
            <nav className="hidden items-center gap-6 md:flex lg:gap-7">
              <a className="text-sm text-slate-600 hover:text-slate-950" href="#product">
                Product
              </a>
              <a className="text-sm text-slate-600 hover:text-slate-950" href="#workflow">
                Workflow
              </a>
              <a className="text-sm text-slate-600 hover:text-slate-950" href="#playground">
                Playground
              </a>
            </nav>

            <button
              type="button"
              onClick={() => setDialogOpen(true)}
              className="inline-flex h-10 shrink-0 items-center justify-center gap-2 rounded-lg bg-slate-950 px-4 text-sm font-semibold text-white transition hover:bg-slate-800"
            >
              Launch
              <ArrowRight className="hidden size-4 sm:block" />
            </button>
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="relative isolate overflow-hidden bg-[#101624] text-white">
        <div
          aria-hidden="true"
          className="absolute inset-0 bg-[linear-gradient(115deg,rgba(34,211,238,0.16)_0%,transparent_34%),linear-gradient(245deg,rgba(16,185,129,0.14)_0%,transparent_30%),linear-gradient(rgba(255,255,255,0.045)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.045)_1px,transparent_1px)] bg-[size:auto,auto,72px_72px,72px_72px]"
        />
        <div className="absolute inset-0 bg-[linear-gradient(90deg,rgba(16,22,36,0.98)_0%,rgba(16,22,36,0.88)_48%,rgba(16,22,36,0.58)_100%)]" />

        <div className="relative mx-auto grid min-h-[calc(100svh-65px)] max-w-7xl items-center gap-12 px-4 py-16 sm:px-6 lg:grid-cols-[0.88fr_1.12fr] lg:px-8">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55 }}
            className="max-w-3xl"
          >
            <p className="mb-5 inline-flex items-center gap-2 rounded-lg border border-white/12 bg-white/8 px-3 py-2 text-sm text-slate-200">
              <span className="size-2 rounded-full bg-emerald-300" />
              Production-ready Advanced RAG
            </p>

            <h1 className="text-4xl font-semibold leading-[1.08] text-white sm:text-5xl lg:text-6xl">
              Nexus AI — Advanced RAG for document intelligence.
            </h1>

            <p className="mt-6 max-w-2xl text-base leading-8 text-slate-300 sm:text-lg">
              Nexus AI gives your RAG system a polished product surface with a real
              playground for document upload, grounded chat, retrieval traces, and
              source review.
            </p>

            <div className="mt-8 flex flex-col gap-3 sm:flex-row">
              <button
                type="button"
                onClick={() => setDialogOpen(true)}
                className="inline-flex h-12 items-center justify-center gap-2 rounded-lg bg-cyan-200 px-5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-100"
              >
                Open playground
                <ArrowRight className="size-4" />
              </button>
              <a
                href="#product"
                className="inline-flex h-12 items-center justify-center rounded-lg border border-white/14 bg-white/8 px-5 text-sm font-medium text-white transition hover:bg-white/12"
              >
                Explore product
              </a>
            </div>

            <div className="mt-10 grid gap-3 sm:grid-cols-3">
              {metrics.map((metric) => (
                <div key={metric.label} className="border-l border-white/14 pl-4">
                  <div className="text-2xl font-semibold">{metric.value}</div>
                  <div className="mt-1 text-xs uppercase text-slate-400">
                    {metric.label}
                  </div>
                </div>
              ))}
            </div>
          </motion.div>

          <ProductPreview />
        </div>
      </section>

      {/* Product section */}
      <section id="product" className="py-16 sm:py-24">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="mb-10 flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
            <div className="max-w-2xl">
              <p className="mb-3 text-sm font-semibold uppercase text-cyan-700">
                Product surface
              </p>
              <h2 className="text-3xl font-semibold leading-tight sm:text-4xl">
                Everything a RAG demo needs to feel production-grade.
              </h2>
            </div>
            <p className="max-w-xl text-sm leading-7 text-slate-600">
              The experience is focused on the core workflow: upload content, query
              against a session, review the answer, and inspect sources.
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            {capabilities.map((capability) => {
              const Icon = capability.icon;
              return (
                <article
                  key={capability.title}
                  className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm shadow-slate-950/[0.03] transition hover:-translate-y-0.5 hover:border-cyan-200 hover:shadow-lg hover:shadow-slate-950/[0.06]"
                >
                  <div className="mb-5 grid size-11 place-items-center rounded-xl bg-cyan-50 text-cyan-700">
                    <Icon className="size-5" />
                  </div>
                  <h3 className="text-lg font-semibold">{capability.title}</h3>
                  <p className="mt-3 text-sm leading-7 text-slate-600">
                    {capability.description}
                  </p>
                </article>
              );
            })}
          </div>
        </div>
      </section>

      {/* Workflow section */}
      <section
        id="workflow"
        className="border-y border-slate-200 bg-white py-16 sm:py-24"
      >
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="grid gap-10 lg:grid-cols-[0.82fr_1.18fr] lg:items-center">
            <div>
              <p className="mb-3 text-sm font-semibold uppercase text-emerald-700">
                Workflow
              </p>
              <h2 className="text-3xl font-semibold leading-tight sm:text-4xl">
                A clean path from raw document to source-backed answer.
              </h2>
              <p className="mt-5 text-sm leading-7 text-slate-600">
                The frontend follows your FastAPI contract directly: `/upload`
                processes the file, and `/chat` answers against the same user_id
                and session.
              </p>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {workflow.map((item, index) => {
                const Icon = item.icon;
                return (
                  <div
                    key={item.label}
                    className="rounded-2xl border border-slate-200 bg-slate-50 p-5 transition hover:border-emerald-200 hover:bg-emerald-50/50"
                  >
                    <div className="mb-8 flex items-center justify-between lg:block">
                      <span className="text-sm font-semibold text-slate-400">
                        {String(index + 1).padStart(2, "0")}
                      </span>
                      <Icon className="size-5 text-slate-700 lg:mt-5" />
                    </div>
                    <div className="text-sm font-semibold">{item.label}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Playground CTA section */}
      <section id="playground" className="bg-[#f6f8fb] py-16 sm:py-24">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-xl shadow-slate-950/[0.05] sm:p-8 lg:p-10">
            <p className="mb-3 text-sm font-semibold uppercase text-amber-700">
              Playground
            </p>
            <div className="flex flex-col justify-between gap-8 lg:flex-row lg:items-end">
              <div>
                <h2 className="max-w-2xl text-3xl font-semibold leading-tight sm:text-4xl">
                  Test the RAG system with real files and real sessions.
                </h2>
                <p className="mt-5 max-w-2xl text-sm leading-7 text-slate-600">
                  The playground includes persistent session workspaces, file upload,
                  grounded chat, loading states, API health, returned source
                  inspection, and responsive desktop/mobile layout.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDialogOpen(true)}
                className="inline-flex h-11 shrink-0 items-center justify-center gap-2 rounded-lg bg-slate-950 px-5 text-sm font-semibold text-white transition hover:bg-slate-800"
              >
                Launch playground
                <ArrowRight className="size-4" />
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Footer CTA */}
      <section className="bg-[#101624] py-12 text-white">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-5 px-4 sm:px-6 md:flex-row md:items-center lg:px-8">
          <div>
            <h2 className="text-2xl font-semibold">
              Ready to validate retrieval quality?
            </h2>
            <p className="mt-2 text-sm text-slate-300">
              Upload a document, ask questions, and inspect the evidence.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setDialogOpen(true)}
            className="inline-flex h-11 items-center gap-2 rounded-lg bg-cyan-200 px-5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-100"
          >
            Open playground
            <ArrowRight className="size-4" />
          </button>
        </div>
      </section>
    </main>
  );
}
