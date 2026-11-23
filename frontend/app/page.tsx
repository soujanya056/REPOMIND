"use client";

import { useEffect, useState, useCallback } from "react";

interface HealthData {
  status: string;
  service: string;
  timestamp?: string;
  latency?: number;
}

interface RepositoryData {
  id: number;
  name: string;
  github_url: string;
  owner: string;
  default_branch: string;
  status: string;
  created_at: string;
  updated_at: string;
  file_count: number;
  chunk_count: number;
  embedding_count?: number;
}

interface ParseResult {
  repository_id: number;
  repository_name: string;
  files_parsed: number;
  chunks_created: number;
  supported_languages: string[];
  skipped_files: number;
}

interface EmbedResult {
  repository_id: number;
  repository_name: string;
  model_name: string;
  dimension: number;
  chunks_embedded: number;
  total_chunks: number;
  status: string;
}

interface SearchResultItem {
  chunk_id: number;
  file_path: string;
  symbol_name: string | null;
  language: string | null;
  start_line: number;
  end_line: number;
  similarity: number;
  content: string;
}

interface SearchResponse {
  repository_id: number;
  repository_name: string;
  query: string;
  model_name: string;
  threshold: number;
  results: SearchResultItem[];
  total_results: number;
  message?: string;
}

interface RAGSourceItem {
  chunk_id: number;
  file_path: string;
  symbol_name: string | null;
  language: string | null;
  start_line: number;
  end_line: number;
  similarity: number;
}

interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: RAGSourceItem[];
  metrics?: {
    retrieval_ms?: number;
    generation_ms?: number;
    total_chunks_retrieved?: number;
  };
  modelProvider?: string;
  modelName?: string;
  timestamp: string;
}

interface ProviderInfo {
  provider: string;
  model: string;
  configured: boolean;
  is_available: boolean;
  is_active: boolean;
  error?: string | null;
}

interface RepositoryImportResult {
  success: boolean;
  message: string;
  repository: RepositoryData;
  files_imported: number;
  languages: Record<string, number>;
}

export default function RepoMindDashboard() {
  const [repoUrl, setRepoUrl] = useState("");
  const [branch, setBranch] = useState("main");

  // Ingestion States
  const [analyzing, setAnalyzing] = useState(false);
  const [importResult, setImportResult] = useState<RepositoryImportResult | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [repositories, setRepositories] = useState<RepositoryData[]>([]);

  // Parse States (per-repository)
  const [parsingRepoId, setParsingRepoId] = useState<number | null>(null);
  const [parseResults, setParseResults] = useState<Record<number, ParseResult>>({});
  const [parseErrors, setParseErrors] = useState<Record<number, string>>({});

  // Embedding States (per-repository)
  const [embeddingRepoId, setEmbeddingRepoId] = useState<number | null>(null);
  const [embedResults, setEmbedResults] = useState<Record<number, EmbedResult>>({});
  const [embedErrors, setEmbedErrors] = useState<Record<number, string>>({});

  // Semantic Search States
  const [searchRepoId, setSearchRepoId] = useState<number | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchResponse, setSearchResponse] = useState<SearchResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);
  const [copiedChunkId, setCopiedChunkId] = useState<number | null>(null);

  // RAG Codebase Assistant States (Phase 7: Configurable LLM-Based RAG Assistant)
  const [chatRepoId, setChatRepoId] = useState<number | null>(null);
  const [chatInput, setChatInput] = useState("");
  const [chatMessages, setChatMessages] = useState<ChatMessageItem[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamAbortController, setStreamAbortController] = useState<AbortController | null>(null);
  const [selectedProvider, setSelectedProvider] = useState<string>("gemini");
  const [providersList, setProvidersList] = useState<ProviderInfo[]>([]);
  const [chatError, setChatError] = useState<string | null>(null);
  const [ragTopK, setRagTopK] = useState(5);
  const [copiedSourceId, setCopiedSourceId] = useState<number | null>(null);

  // Backend Health State
  const [health, setHealth] = useState<HealthData | null>(null);
  const [backendLoading, setBackendLoading] = useState(true);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);

  const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

  const fetchProviders = useCallback(async () => {
    try {
      const res = await fetch(`${apiUrl}/api/llm/providers`, { cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        setProvidersList(data.providers || []);
        if (data.active_provider) {
          setSelectedProvider(data.active_provider);
        }
      }
    } catch {
      // Backend may be offline, ignore silently
    }
  }, [apiUrl]);

  const fetchRepositories = useCallback(async () => {
    try {
      const res = await fetch(`${apiUrl}/api/repositories`, { cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        setRepositories(data);
        setSearchRepoId((prev) => {
          if (prev && data.some((r: RepositoryData) => r.id === prev)) return prev;
          const withEmbeds = data.find((r: RepositoryData) => (r.embedding_count || 0) > 0);
          return withEmbeds ? withEmbeds.id : (data[0]?.id || null);
        });
        setChatRepoId((prev) => {
          if (prev && data.some((r: RepositoryData) => r.id === prev)) return prev;
          const withEmbeds = data.find((r: RepositoryData) => (r.embedding_count || 0) > 0);
          return withEmbeds ? withEmbeds.id : (data[0]?.id || null);
        });
      }
    } catch {
      // Backend may be offline, ignore silently
    }
  }, [apiUrl]);

  const pingBackend = useCallback(
    async (showLoadingState = true) => {
      if (showLoadingState) {
        setBackendLoading(true);
      }
      const startTime = performance.now();

      try {
        const res = await fetch(`${apiUrl}/api/health`, {
          cache: "no-store",
        });

        const elapsed = Math.round(performance.now() - startTime);

        if (!res.ok) {
          throw new Error(`HTTP ${res.status}: ${res.statusText}`);
        }

        const data = await res.json();
        setHealth({
          ...data,
          latency: elapsed,
          timestamp: new Date().toLocaleTimeString(),
        });
        setBackendError(null);
        setLastChecked(new Date());
        void fetchRepositories();
        void fetchProviders();
      } catch (err: unknown) {
        const message =
          err instanceof Error
            ? err.message
            : "Unable to connect to FastAPI backend";
        setBackendError(message);
        setHealth(null);
        setLastChecked(new Date());
      } finally {
        setBackendLoading(false);
      }
    },
    [apiUrl, fetchRepositories, fetchProviders]
  );

  useEffect(() => {
    let ignore = false;

    const executeCheck = async () => {
      const startTime = performance.now();
      try {
        const res = await fetch(`${apiUrl}/api/health`, {
          cache: "no-store",
        });

        const elapsed = Math.round(performance.now() - startTime);

        if (!res.ok) {
          throw new Error(`HTTP ${res.status}: ${res.statusText}`);
        }

        const data = await res.json();
        if (!ignore) {
          setHealth({
            ...data,
            latency: elapsed,
            timestamp: new Date().toLocaleTimeString(),
          });
          setBackendError(null);
          setBackendLoading(false);
          setLastChecked(new Date());
        }

        // Also fetch repositories and LLM providers
        void fetchRepositories();
        void fetchProviders();
      } catch (err: unknown) {
        if (!ignore) {
          const message =
            err instanceof Error
              ? err.message
              : "Unable to connect to FastAPI backend";
          setBackendError(message);
          setHealth(null);
          setBackendLoading(false);
          setLastChecked(new Date());
        }
      }
    };

    void executeCheck();
    const interval = setInterval(executeCheck, 30000);

    return () => {
      ignore = true;
      clearInterval(interval);
    };
  }, [apiUrl, fetchProviders, fetchRepositories]);

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!repoUrl.trim()) return;

    setAnalyzing(true);
    setImportError(null);
    setImportResult(null);

    try {
      const res = await fetch(`${apiUrl}/api/repositories/import`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          github_url: repoUrl.trim(),
          branch: branch.trim() || "main",
        }),
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || `Repository ingestion failed with HTTP ${res.status}`);
      }

      setImportResult(data);
      void fetchRepositories();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to import GitHub repository";
      setImportError(msg);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleParse = async (repoId: number) => {
    setParsingRepoId(repoId);
    setParseErrors((prev) => { const n = { ...prev }; delete n[repoId]; return n; });

    try {
      const res = await fetch(`${apiUrl}/api/repositories/${repoId}/parse`, {
        method: "POST",
      });
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || `Parse failed with HTTP ${res.status}`);
      }

      setParseResults((prev) => ({ ...prev, [repoId]: data as ParseResult }));
      void fetchRepositories();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Parse failed";
      setParseErrors((prev) => ({ ...prev, [repoId]: msg }));
    } finally {
      setParsingRepoId(null);
    }
  };

  const handleEmbed = async (repoId: number) => {
    setEmbeddingRepoId(repoId);
    setEmbedErrors((prev) => { const n = { ...prev }; delete n[repoId]; return n; });

    try {
      const res = await fetch(`${apiUrl}/api/repositories/${repoId}/embed`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || `Embedding failed with HTTP ${res.status}`);
      }

      setEmbedResults((prev) => ({ ...prev, [repoId]: data as EmbedResult }));
      void fetchRepositories();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Embedding generation failed";
      setEmbedErrors((prev) => ({ ...prev, [repoId]: msg }));
    } finally {
      setEmbeddingRepoId(null);
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim() || !searchRepoId) return;

    setSearchLoading(true);
    setSearchError(null);
    setHasSearched(true);

    try {
      const res = await fetch(`${apiUrl}/api/repositories/${searchRepoId}/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: searchQuery.trim(),
          top_k: topK,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Search failed with HTTP ${res.status}`);
      }
      setSearchResponse(data as SearchResponse);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Search failed";
      setSearchError(msg);
      setSearchResponse(null);
    } finally {
      setSearchLoading(false);
    }
  };

  const handleCopyCode = (chunkId: number, code: string) => {
    void navigator.clipboard.writeText(code);
    setCopiedChunkId(chunkId);
    setTimeout(() => setCopiedChunkId(null), 2000);
  };

  const handleCopySource = (sourceId: number, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedSourceId(sourceId);
    setTimeout(() => setCopiedSourceId(null), 2000);
  };

  const handleSendChat = async (e?: React.FormEvent, overrideQuestion?: string) => {
    if (e) e.preventDefault();
    const questionText = (overrideQuestion || chatInput).trim();
    if (!questionText || !chatRepoId || isStreaming) return;

    setChatError(null);
    setChatInput("");

    const userMsgId = typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : "user-msg";
    const assistantMsgId = typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : "assistant-msg";

    const newUserMsg: ChatMessageItem = {
      id: userMsgId,
      role: "user",
      content: questionText,
      timestamp: "Just now",
    };

    const newAssistantMsg: ChatMessageItem = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      modelProvider: selectedProvider,
      timestamp: "Just now",
    };

    setChatMessages((prev) => [...prev, newUserMsg, newAssistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    setStreamAbortController(controller);

    try {
      const recentHistory = chatMessages.slice(-4).map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const res = await fetch(`${apiUrl}/api/repositories/${chatRepoId}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          question: questionText,
          top_k: ragTopK,
          stream: true,
          provider: selectedProvider,
          conversation_history: recentHistory.length > 0 ? recentHistory : undefined,
        }),
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => null);
        throw new Error(errJson?.detail || `HTTP ${res.status}: ${res.statusText}`);
      }

      if (!res.body) {
        throw new Error("No response body received from server");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data: ")) continue;
          const jsonStr = trimmed.slice(6).trim();
          if (!jsonStr) continue;

          try {
            const event = JSON.parse(jsonStr);

            if (event.type === "start") {
              setChatMessages((prev) =>
                prev.map((msg) =>
                  msg.id === assistantMsgId
                    ? { ...msg, modelProvider: event.model_provider, modelName: event.model_name }
                    : msg
                )
              );
            } else if (event.type === "token") {
              setChatMessages((prev) =>
                prev.map((msg) =>
                  msg.id === assistantMsgId
                    ? { ...msg, content: msg.content + event.content }
                    : msg
                )
              );
            } else if (event.type === "done") {
              setChatMessages((prev) =>
                prev.map((msg) =>
                  msg.id === assistantMsgId
                    ? {
                        ...msg,
                        sources: event.sources,
                        metrics: event.metrics,
                        modelProvider: event.model_provider || msg.modelProvider,
                        modelName: event.model_name || msg.modelName,
                      }
                    : msg
                )
              );
            } else if (event.type === "error") {
              setChatError(event.message || "An error occurred during generation");
            }
          } catch {
            // Ignore parse errors on partial chunks
          }
        }
      }
    } catch (err: unknown) {
      if (err instanceof Error && err.name === "AbortError") {
        // Stream aborted by user deliberately
      } else {
        const msg = err instanceof Error ? err.message : "Failed to generate answer";
        setChatError(msg);
        setChatMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId && !m.content
              ? { ...m, content: `Error: ${msg}` }
              : m
          )
        );
      }
    } finally {
      setIsStreaming(false);
      setStreamAbortController(null);
    }
  };

  const handleStopGeneration = () => {
    if (streamAbortController) {
      streamAbortController.abort();
      setIsStreaming(false);
      setStreamAbortController(null);
    }
  };

  const handleClearChat = () => {
    if (isStreaming && streamAbortController) {
      streamAbortController.abort();
      setIsStreaming(false);
      setStreamAbortController(null);
    }
    setChatMessages([]);
    setChatError(null);
  };

  const sampleRepos = [
    { name: "octocat/Spoon-Knife (Quick Test)", url: "https://github.com/octocat/Spoon-Knife", branch: "main" },
    { name: "fastapi/fastapi", url: "https://github.com/fastapi/fastapi", branch: "master" },
    { name: "pallets/flask", url: "https://github.com/pallets/flask", branch: "main" },
    { name: "psf/requests", url: "https://github.com/psf/requests", branch: "main" },
  ];

  const totalFilesIndexed = repositories.reduce((sum, r) => sum + (r.file_count || 0), 0);

  return (
    <div className="min-h-screen flex flex-col bg-zinc-950 text-zinc-100">
      {/* Top Navigation */}
      <header className="sticky top-0 z-40 border-b border-zinc-800/80 bg-zinc-950/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-tr from-indigo-600 via-violet-600 to-cyan-400 p-[1px] flex items-center justify-center shadow-lg shadow-indigo-500/20">
              <div className="h-full w-full bg-zinc-950 rounded-[11px] flex items-center justify-center">
                <svg
                  className="w-5 h-5 text-indigo-400"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M13 10V3L4 14h7v7l9-11h-7z"
                  />
                </svg>
              </div>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-lg tracking-tight text-white">
                  RepoMind
                </span>
                <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded-full bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
                  AI Platform
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-4">
            {/* Backend Health Badge */}
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-zinc-900 border border-zinc-800 text-xs">
              <span className="text-zinc-400 font-medium hidden sm:inline">
                Backend:
              </span>
              {backendLoading ? (
                <div className="flex items-center gap-1.5 text-amber-400">
                  <span className="relative flex h-2 w-2">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-amber-400 opacity-75"></span>
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-amber-500"></span>
                  </span>
                  <span>Connecting...</span>
                </div>
              ) : health?.status === "healthy" ? (
                <div className="flex items-center gap-1.5 text-emerald-400 font-medium">
                  <span className="relative flex h-2 w-2">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                  </span>
                  <span>Online</span>
                  {health.latency !== undefined && (
                    <span className="text-zinc-500 text-[10px]">
                      ({health.latency}ms)
                    </span>
                  )}
                </div>
              ) : (
                <div className="flex items-center gap-1.5 text-rose-400 font-medium">
                  <span className="h-2 w-2 rounded-full bg-rose-500"></span>
                  <span>Offline</span>
                </div>
              )}

              <button
                onClick={() => pingBackend(true)}
                title="Refresh backend status"
                className="ml-1 text-zinc-400 hover:text-zinc-200 transition-colors cursor-pointer"
              >
                <svg
                  className={`w-3.5 h-3.5 ${backendLoading ? "animate-spin" : ""}`}
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
                  />
                </svg>
              </button>
            </div>

            <a
              href={`${apiUrl}/docs`}
              target="_blank"
              rel="noreferrer"
              className="text-xs font-medium px-3 py-1.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-zinc-300 border border-zinc-800 transition-colors hidden md:inline-flex items-center gap-1.5"
            >
              <span>API Docs</span>
              <svg
                className="w-3 h-3 text-zinc-400"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth="2"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14"
                />
              </svg>
            </a>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-10">
        {/* Hero Section */}
        <div className="relative text-center max-w-3xl mx-auto space-y-4 pt-4">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-zinc-900 border border-zinc-800 text-xs text-zinc-300">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
            <span>Phase 7: Configurable LLM-Based RAG Assistant Active (Gemini / OpenAI / Ollama)</span>
          </div>

          <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight text-white">
            AI-Powered GitHub Repository Intelligence
          </h1>

          <p className="text-base sm:text-lg text-zinc-400 leading-relaxed">
            Connect repositories, clone source trees safely, catalog files, and
            prepare codebases for AST parsing and semantic vector search.
          </p>
        </div>

        {/* Repository Connect Box */}
        <div className="max-w-3xl mx-auto">
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6 shadow-2xl backdrop-blur-sm space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-zinc-100 flex items-center gap-2">
                <svg
                  className="w-5 h-5 text-indigo-400"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M10 20l4-16m4 4l4 4-4 4M6 16l-4-4 4-4"
                  />
                </svg>
                Import & Ingest GitHub Repository
              </h2>
              <span className="text-xs text-zinc-500">
                Safe Shallow Clone &bull; Public Repos
              </span>
            </div>

            <form onSubmit={handleAnalyze} className="space-y-4">
              <div className="flex flex-col sm:flex-row gap-3">
                <div className="relative flex-1">
                  <div className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none text-zinc-500">
                    <svg
                      className="w-4 h-4"
                      fill="currentColor"
                      viewBox="0 0 24 24"
                    >
                      <path
                        fillRule="evenodd"
                        clipRule="evenodd"
                        d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
                      />
                    </svg>
                  </div>
                  <input
                    type="url"
                    value={repoUrl}
                    onChange={(e) => setRepoUrl(e.target.value)}
                    placeholder="https://github.com/organization/repository"
                    required
                    className="w-full pl-10 pr-4 py-2.5 bg-zinc-950 border border-zinc-800 rounded-xl text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all"
                  />
                </div>

                <div className="w-full sm:w-36">
                  <input
                    type="text"
                    value={branch}
                    onChange={(e) => setBranch(e.target.value)}
                    placeholder="Branch (main)"
                    className="w-full px-3 py-2.5 bg-zinc-950 border border-zinc-800 rounded-xl text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all text-center sm:text-left"
                  />
                </div>

                <button
                  type="submit"
                  disabled={analyzing}
                  className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 active:bg-indigo-700 text-white font-medium text-sm rounded-xl transition-all shadow-lg shadow-indigo-600/20 flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
                >
                  {analyzing ? (
                    <>
                      <svg
                        className="animate-spin w-4 h-4 text-white"
                        fill="none"
                        viewBox="0 0 24 24"
                      >
                        <circle
                          className="opacity-25"
                          cx="12"
                          cy="12"
                          r="10"
                          stroke="currentColor"
                          strokeWidth="4"
                        />
                        <path
                          className="opacity-75"
                          fill="currentColor"
                          d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                        />
                      </svg>
                      <span>Cloning & Ingesting...</span>
                    </>
                  ) : (
                    <>
                      <span>Import & Ingest</span>
                      <svg
                        className="w-4 h-4"
                        fill="none"
                        viewBox="0 0 24 24"
                        stroke="currentColor"
                        strokeWidth="2"
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          d="M14 5l7 7m0 0l-7 7m7-7H3"
                        />
                      </svg>
                    </>
                  )}
                </button>
              </div>

              {/* Sample Repository Chips */}
              <div className="flex flex-wrap items-center gap-2 pt-1">
                <span className="text-xs text-zinc-500">Try sample repos:</span>
                {sampleRepos.map((sample) => (
                  <button
                    key={sample.name}
                    type="button"
                    onClick={() => {
                      setRepoUrl(sample.url);
                      setBranch(sample.branch);
                    }}
                    className="text-xs px-2.5 py-1 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-zinc-400 hover:text-zinc-200 transition-colors cursor-pointer"
                  >
                    {sample.name}
                  </button>
                ))}
              </div>
            </form>

            {/* Ingestion Loading Indicator */}
            {analyzing && (
              <div className="p-4 rounded-xl bg-indigo-500/10 border border-indigo-500/20 text-indigo-300 text-xs leading-relaxed flex items-center gap-3">
                <div className="relative flex h-3 w-3">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-indigo-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-3 w-3 bg-indigo-500"></span>
                </div>
                <div>
                  <span className="font-semibold text-white block">Cloning repository from GitHub...</span>
                  <span className="text-zinc-400">Performing shallow single-branch clone and cataloging source code files.</span>
                </div>
              </div>
            )}

            {/* Error Message */}
            {importError && (
              <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs space-y-1">
                <div className="flex items-center gap-2 font-semibold text-rose-400">
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  <span>Repository Ingestion Error</span>
                </div>
                <p className="text-zinc-300 leading-relaxed pl-6">{importError}</p>
              </div>
            )}

            {/* Success Card */}
            {importResult && (
              <div className="p-5 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-xs space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-emerald-400 font-semibold">
                    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                    </svg>
                    <span>{importResult.message}</span>
                  </div>
                  <span className="px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 font-medium text-[10px] uppercase">
                    {importResult.repository.status}
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-emerald-500/20 text-zinc-300">
                  <div className="p-2.5 rounded-lg bg-zinc-950/70">
                    <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Repository</span>
                    <a
                      href={importResult.repository.github_url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-white hover:text-indigo-400 font-medium truncate block underline"
                    >
                      {importResult.repository.owner}/{importResult.repository.name}
                    </a>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-950/70">
                    <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Branch</span>
                    <span className="font-mono text-white">{importResult.repository.default_branch}</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-950/70">
                    <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Files Indexed</span>
                    <span className="font-semibold text-emerald-400">{importResult.files_imported} files</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-950/70">
                    <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Database ID</span>
                    <span className="font-mono text-zinc-400">#{importResult.repository.id}</span>
                  </div>
                </div>

                {/* Languages Breakdown */}
                {Object.keys(importResult.languages).length > 0 && (
                  <div className="pt-2 flex flex-wrap items-center gap-1.5">
                    <span className="text-zinc-400 text-[11px]">Detected languages:</span>
                    {Object.entries(importResult.languages).map(([lang, count]) => (
                      <span
                        key={lang}
                        className="px-2 py-0.5 rounded-md bg-zinc-900 border border-zinc-800 text-zinc-300 text-[11px] font-mono"
                      >
                        {lang}: <strong className="text-indigo-400">{count}</strong>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Live System Diagnostics Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {/* Card 1: FastAPI Backend */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Backend API
              </span>
              {health?.status === "healthy" ? (
                <span className="h-2 w-2 rounded-full bg-emerald-500"></span>
              ) : (
                <span className="h-2 w-2 rounded-full bg-rose-500"></span>
              )}
            </div>
            <div>
              <div className="text-xl font-bold text-white">FastAPI 0.165</div>
              <div className="text-xs text-zinc-500 mt-0.5">
                Port: 8000 (Uvicorn ASGI)
              </div>
            </div>
            <div className="pt-2 border-t border-zinc-800/80 flex items-center justify-between text-xs">
              <span className="text-zinc-400">Status</span>
              <span
                className={`font-medium ${health?.status === "healthy" ? "text-emerald-400" : "text-rose-400"}`}
              >
                {health?.status === "healthy" ? "Operational" : "Disconnected"}
              </span>
            </div>
          </div>

          {/* Card 2: PostgreSQL & pgvector */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Vector Database
              </span>
              <span className="h-2 w-2 rounded-full bg-indigo-500"></span>
            </div>
            <div>
              <div className="text-xl font-bold text-white">pgvector:pg16</div>
              <div className="text-xs text-zinc-500 mt-0.5">
                Port: 5432 (Docker Compose)
              </div>
            </div>
            <div className="pt-2 border-t border-zinc-800/80 flex items-center justify-between text-xs">
              <span className="text-zinc-400">Extension</span>
              <span className="font-medium text-indigo-400">
                vector (active)
              </span>
            </div>
          </div>

          {/* Card 3: Indexed Repositories */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Repositories
              </span>
              <span className="h-2 w-2 rounded-full bg-cyan-500"></span>
            </div>
            <div>
              <div className="text-xl font-bold text-white">
                {repositories.length} {repositories.length === 1 ? "Repo" : "Repos"}
              </div>
              <div className="text-xs text-zinc-500 mt-0.5">
                {totalFilesIndexed} files stored in DB
              </div>
            </div>
            <div className="pt-2 border-t border-zinc-800/80 flex items-center justify-between text-xs">
              <span className="text-zinc-400">Ingestion</span>
              <span className="font-medium text-cyan-400">Phase 3 Live</span>
            </div>
          </div>

          {/* Card 4: Embeddings & AI */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Embeddings & AI
              </span>
              <span className="h-2 w-2 rounded-full bg-emerald-500"></span>
            </div>
            <div>
              <div className="text-xl font-bold text-white">384 Dimensions</div>
              <div className="text-xs text-zinc-500 mt-0.5">
                all-MiniLM-L6-v2 &bull; pgvector
              </div>
            </div>
            <div className="pt-2 border-t border-zinc-800/80 flex items-center justify-between text-xs">
              <span className="text-zinc-400">Dense Vectors</span>
              <span className="font-medium text-emerald-400">Phase 5 Live</span>
            </div>
          </div>
        </div>

        {/* Ingested Repositories List */}
        {repositories.length > 0 && (
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-semibold text-white">
                  Ingested Repositories in PostgreSQL
                </h3>
                <p className="text-xs text-zinc-400">
                  Parse code with Tree-sitter, then generate 384-dimensional vector embeddings with Sentence Transformers.
                </p>
              </div>
              <button
                onClick={fetchRepositories}
                className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-xs font-medium text-zinc-200 transition-colors flex items-center gap-1.5 cursor-pointer"
              >
                <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
                </svg>
                Refresh List
              </button>
            </div>

            <div className="space-y-3">
              {repositories.map((repo) => (
                <div key={repo.id} className="rounded-xl border border-zinc-800 bg-zinc-950/50 p-4 space-y-3">
                  {/* Row 1: name + status + meta */}
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-sm text-white">
                          {repo.owner}/{repo.name}
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-medium">
                          {repo.status}
                        </span>
                        {repo.chunk_count > 0 && (
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-violet-500/10 text-violet-400 border border-violet-500/20 font-medium">
                            {repo.chunk_count} chunks
                          </span>
                        )}
                        {(repo.embedding_count || 0) > 0 && (
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-medium">
                            {repo.embedding_count} vectors (384d)
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-zinc-500 font-mono mt-0.5 flex items-center gap-3">
                        <span>branch: {repo.default_branch}</span>
                        <span>&bull;</span>
                        <span>{repo.file_count} files</span>
                        <span>&bull;</span>
                        <a
                          href={repo.github_url}
                          target="_blank"
                          rel="noreferrer"
                          className="text-indigo-400 hover:underline"
                        >
                          GitHub &#8599;
                        </a>
                      </div>
                    </div>

                    {/* Action buttons */}
                    <div className="flex items-center gap-2 shrink-0">
                      {/* Parse Code button */}
                      <button
                        onClick={() => handleParse(repo.id)}
                        disabled={parsingRepoId === repo.id || embeddingRepoId === repo.id}
                        className="px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 disabled:opacity-50 text-xs font-medium text-white transition-colors flex items-center gap-1.5 cursor-pointer"
                        title="Run Tree-sitter AST parsing on this repository"
                      >
                        {parsingRepoId === repo.id ? (
                          <>
                            <svg className="animate-spin w-3.5 h-3.5" fill="none" viewBox="0 0 24 24">
                              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                            </svg>
                            <span>Parsing...</span>
                          </>
                        ) : (
                          <>
                            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                              <path strokeLinecap="round" strokeLinejoin="round" d="M10 20l4-16m4 4l4 4-4 4M6 16l-4-4 4-4" />
                            </svg>
                            <span>Parse Code</span>
                          </>
                        )}
                      </button>

                      {/* Embed Code button */}
                      <button
                        onClick={() => handleEmbed(repo.id)}
                        disabled={embeddingRepoId === repo.id || parsingRepoId === repo.id || (repo.chunk_count || 0) === 0}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 disabled:hover:bg-emerald-600 text-xs font-medium text-white transition-colors flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed shadow-sm"
                        title={(repo.chunk_count || 0) === 0 ? "Parse code chunks first before generating embeddings" : "Generate 384-dimensional dense vectors with all-MiniLM-L6-v2"}
                      >
                        {embeddingRepoId === repo.id ? (
                          <>
                            <svg className="animate-spin w-3.5 h-3.5" fill="none" viewBox="0 0 24 24">
                              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                            </svg>
                            <span>Embedding...</span>
                          </>
                        ) : (
                          <>
                            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                              <path strokeLinecap="round" strokeLinejoin="round" d="M13 10V3L4 14h7v7l9-11h-7z" />
                            </svg>
                            <span>Embed Code</span>
                          </>
                        )}
                      </button>

                      {/* Search Code button */}
                      <button
                        onClick={() => {
                          setSearchRepoId(repo.id);
                          const el = document.getElementById("semantic-search");
                          if (el) el.scrollIntoView({ behavior: "smooth" });
                        }}
                        disabled={(repo.embedding_count || 0) === 0}
                        className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:hover:bg-indigo-600 text-xs font-medium text-white transition-colors flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed shadow-sm"
                        title={(repo.embedding_count || 0) === 0 ? "Generate embeddings first before searching" : "Semantic search within this repository"}
                      >
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                          <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                        </svg>
                        <span>Search</span>
                      </button>

                      {/* Ask AI button */}
                      <button
                        onClick={() => {
                          setChatRepoId(repo.id);
                          const el = document.getElementById("ai-assistant");
                          if (el) el.scrollIntoView({ behavior: "smooth" });
                        }}
                        disabled={(repo.embedding_count || 0) === 0}
                        className="px-3 py-1.5 rounded-lg bg-pink-600 hover:bg-pink-500 disabled:opacity-40 disabled:hover:bg-pink-600 text-xs font-medium text-white transition-colors flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed shadow-sm"
                        title={(repo.embedding_count || 0) === 0 ? "Generate embeddings first before asking AI" : "Ask AI Code Assistant grounded questions"}
                      >
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                          <path strokeLinecap="round" strokeLinejoin="round" d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z" />
                        </svg>
                        <span>Ask AI</span>
                      </button>
                    </div>
                  </div>

                  {/* Parse loading state */}
                  {parsingRepoId === repo.id && (
                    <div className="p-3 rounded-lg bg-violet-500/10 border border-violet-500/20 text-violet-300 text-xs flex items-center gap-2">
                      <span className="relative flex h-2 w-2">
                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-violet-400 opacity-75"></span>
                        <span className="relative inline-flex rounded-full h-2 w-2 bg-violet-500"></span>
                      </span>
                      <span>Cloning and parsing with Tree-sitter AST... this may take 20–60 seconds.</span>
                    </div>
                  )}

                  {/* Embedding loading state */}
                  {embeddingRepoId === repo.id && (
                    <div className="p-3 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-xs flex items-center gap-2">
                      <span className="relative flex h-2 w-2">
                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                        <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                      </span>
                      <span>Encoding code chunks with Sentence Transformers (all-MiniLM-L6-v2, 384 dimensions)...</span>
                    </div>
                  )}

                  {/* Parse error */}
                  {parseErrors[repo.id] && (
                    <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs flex items-start gap-2">
                      <svg className="w-3.5 h-3.5 mt-0.5 shrink-0 text-rose-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                      </svg>
                      <span>{parseErrors[repo.id]}</span>
                    </div>
                  )}

                  {/* Embedding error */}
                  {embedErrors[repo.id] && (
                    <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs flex items-start gap-2">
                      <svg className="w-3.5 h-3.5 mt-0.5 shrink-0 text-rose-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                      </svg>
                      <span>{embedErrors[repo.id]}</span>
                    </div>
                  )}

                  {/* Parse success result */}
                  {parseResults[repo.id] && (
                    <div className="p-3 rounded-lg bg-violet-500/10 border border-violet-500/20 text-xs space-y-2">
                      <div className="flex items-center gap-2 text-violet-300 font-semibold">
                        <svg className="w-3.5 h-3.5 text-violet-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                          <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                        </svg>
                        AST Parsing Complete
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Files Parsed</span>
                          <span className="font-semibold text-white">{parseResults[repo.id].files_parsed}</span>
                        </div>
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Chunks Created</span>
                          <span className="font-semibold text-violet-400">{parseResults[repo.id].chunks_created}</span>
                        </div>
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Skipped</span>
                          <span className="font-semibold text-zinc-400">{parseResults[repo.id].skipped_files}</span>
                        </div>
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Languages</span>
                          <span className="font-mono text-cyan-400">{parseResults[repo.id].supported_languages.join(", ") || "—"}</span>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Embedding success result */}
                  {embedResults[repo.id] && (
                    <div className="p-3 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-xs space-y-2">
                      <div className="flex items-center gap-2 text-emerald-300 font-semibold">
                        <svg className="w-3.5 h-3.5 text-emerald-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                          <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                        </svg>
                        Vector Embedding Generation Complete
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Model</span>
                          <span className="font-mono text-white text-[11px] truncate block">{embedResults[repo.id].model_name}</span>
                        </div>
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Dimensions</span>
                          <span className="font-semibold text-emerald-400">{embedResults[repo.id].dimension}D vector</span>
                        </div>
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">Vectors Stored</span>
                          <span className="font-semibold text-emerald-400">{embedResults[repo.id].chunks_embedded} / {embedResults[repo.id].total_chunks}</span>
                        </div>
                        <div className="p-2 rounded-lg bg-zinc-950/70">
                          <span className="text-zinc-500 block text-[10px] uppercase font-semibold">pgvector Status</span>
                          <span className="font-semibold text-emerald-300 capitalize">{embedResults[repo.id].status}</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Semantic Code Search Section (Phase 6) */}
        <div id="semantic-search" className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6 shadow-2xl backdrop-blur-sm space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-zinc-800/80 pb-4">
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-white flex items-center gap-2">
                  <svg className="w-5 h-5 text-indigo-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                  </svg>
                  Semantic Code Search
                </h2>
                <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  Phase 6 Live
                </span>
              </div>
              <p className="text-xs text-zinc-400 mt-1">
                Natural-language concept search across indexed code chunks using Sentence Transformers and pgvector cosine similarity.
              </p>
            </div>

            {/* Target Repository Selector */}
            <div className="flex items-center gap-2">
              <label htmlFor="repo-search-select" className="text-xs text-zinc-400 font-medium shrink-0">Repository:</label>
              <select
                id="repo-search-select"
                value={searchRepoId || ""}
                onChange={(e) => {
                  setSearchRepoId(Number(e.target.value));
                  setSearchResponse(null);
                  setHasSearched(false);
                }}
                className="px-3 py-1.5 bg-zinc-950 border border-zinc-800 rounded-lg text-xs text-zinc-200 focus:outline-none focus:ring-2 focus:ring-indigo-500/50"
              >
                {repositories.length === 0 ? (
                  <option value="">No repositories available</option>
                ) : (
                  repositories.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.owner}/{r.name} ({(r.embedding_count || 0)} vectors)
                    </option>
                  ))
                )}
              </select>
            </div>
          </div>

          {/* Search Input Form */}
          <form onSubmit={handleSearch} className="space-y-3">
            <div className="flex flex-col sm:flex-row gap-3">
              <div className="relative flex-1">
                <div className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none text-zinc-500">
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                  </svg>
                </div>
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Ask a question or describe code, e.g. 'Find the function that validates an encryption key'..."
                  required
                  className="w-full pl-10 pr-4 py-2.5 bg-zinc-950 border border-zinc-800 rounded-xl text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all"
                />
              </div>

              {/* Top-K Selector & Submit Button */}
              <div className="flex items-center gap-2">
                <span className="text-xs text-zinc-500 hidden sm:inline">Limit:</span>
                <select
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="px-3 py-2.5 bg-zinc-950 border border-zinc-800 rounded-xl text-xs text-zinc-200 focus:outline-none focus:ring-2 focus:ring-indigo-500/50"
                >
                  <option value={3}>Top 3</option>
                  <option value={5}>Top 5</option>
                  <option value={10}>Top 10</option>
                  <option value={20}>Top 20</option>
                </select>

                <button
                  type="submit"
                  disabled={searchLoading || !searchRepoId}
                  className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-medium text-sm rounded-xl transition-all shadow-lg shadow-indigo-600/20 flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed shrink-0"
                >
                  {searchLoading ? (
                    <>
                      <svg className="animate-spin w-4 h-4 text-white" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                      </svg>
                      <span>Searching...</span>
                    </>
                  ) : (
                    <>
                      <span>Search Code</span>
                      <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M14 5l7 7m0 0l-7 7m7-7H3" />
                      </svg>
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Example Queries */}
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <span className="text-xs text-zinc-500">Example queries:</span>
              {[
                "Find function responsible for encrypting files",
                "Where is the file decryption logic implemented?",
                "Server socket connection and listening",
                "Function that initializes GUI application",
                "Generate ransomware victim key",
              ].map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => setSearchQuery(q)}
                  className="text-xs px-2.5 py-1 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-zinc-400 hover:text-indigo-300 transition-colors cursor-pointer"
                >
                  &ldquo;{q}&rdquo;
                </button>
              ))}
            </div>
          </form>

          {/* Search Loading Indicator */}
          {searchLoading && (
            <div className="p-4 rounded-xl bg-indigo-500/10 border border-indigo-500/20 text-indigo-300 text-xs flex items-center gap-3">
              <div className="relative flex h-3 w-3">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-indigo-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-3 w-3 bg-indigo-500"></span>
              </div>
              <div>
                <span className="font-semibold text-white block">Encoding query &amp; ranking vectors...</span>
                <span className="text-zinc-400">Computing 384-dimensional dense query vector and querying pgvector via cosine distance.</span>
              </div>
            </div>
          )}

          {/* Search Error State */}
          {searchError && (
            <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs space-y-1">
              <div className="flex items-center gap-2 font-semibold text-rose-400">
                <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
                <span>Semantic Search Error</span>
              </div>
              <p className="text-zinc-300 leading-relaxed pl-6">{searchError}</p>
            </div>
          )}

          {/* Empty Results State */}
          {!searchLoading && hasSearched && searchResponse && searchResponse.results.length === 0 && (
            <div className="p-6 rounded-xl bg-zinc-950/70 border border-zinc-800 text-center space-y-2">
              <div className="w-10 h-10 mx-auto rounded-full bg-zinc-900 border border-zinc-800 flex items-center justify-center text-zinc-500">
                <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M9.172 16.172a4 4 0 015.656 0M9 10h.01M15 10h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <div className="text-sm font-semibold text-zinc-300">No strong semantic matches found</div>
              <p className="text-xs text-zinc-500 max-w-md mx-auto">
                {searchResponse.message || `No code chunks met the similarity threshold (≥ ${(searchResponse.threshold * 100).toFixed(0)}%). Try rephrasing your search query or using more descriptive keywords.`}
              </p>
            </div>
          )}

          {/* Search Results Display */}
          {!searchLoading && searchResponse && searchResponse.results.length > 0 && (
            <div className="space-y-4 pt-2">
              <div className="flex items-center justify-between text-xs text-zinc-400 px-1">
                <span>
                  Showing <strong className="text-white">{searchResponse.results.length}</strong> most relevant code chunks for &ldquo;<strong className="text-indigo-300">{searchResponse.query}</strong>&rdquo;
                </span>
                <span className="font-mono text-zinc-500">
                  Model: {searchResponse.model_name} &bull; pgvector
                </span>
              </div>

              <div className="space-y-3">
                {searchResponse.results.map((result, idx) => (
                  <div
                    key={result.chunk_id}
                    className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-4 space-y-3 hover:border-zinc-700/80 transition-colors"
                  >
                    {/* Result Header */}
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-400">
                          #{idx + 1}
                        </span>
                        <span className="text-sm font-bold font-mono text-white">
                          {result.symbol_name || "module"}
                        </span>
                        <span className="text-xs text-zinc-400 font-mono">
                          {result.file_path}
                        </span>
                        <span className="text-[10px] text-zinc-500 font-mono">
                          (lines {result.start_line}&ndash;{result.end_line})
                        </span>
                        {result.language && (
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-zinc-900 border border-zinc-800 text-zinc-300 uppercase font-medium">
                            {result.language}
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-2">
                        {/* Similarity Score Badge */}
                        <div
                          className={`text-xs px-2.5 py-1 rounded-full border font-semibold flex items-center gap-1.5 ${
                            result.similarity >= 0.70
                              ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                              : result.similarity >= 0.40
                              ? "bg-cyan-500/10 text-cyan-400 border-cyan-500/30"
                              : "bg-indigo-500/10 text-indigo-400 border-indigo-500/30"
                          }`}
                        >
                          <span className="w-1.5 h-1.5 rounded-full bg-current"></span>
                          <span>{(result.similarity * 100).toFixed(1)}% Match</span>
                        </div>

                        {/* Copy Code Button */}
                        <button
                          onClick={() => handleCopyCode(result.chunk_id, result.content)}
                          className="px-2.5 py-1 rounded-lg bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-400 hover:text-zinc-200 transition-colors flex items-center gap-1 cursor-pointer"
                          title="Copy code snippet to clipboard"
                        >
                          {copiedChunkId === result.chunk_id ? (
                            <>
                              <svg className="w-3.5 h-3.5 text-emerald-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                                <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                              </svg>
                              <span className="text-emerald-400">Copied!</span>
                            </>
                          ) : (
                            <>
                              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                                <path strokeLinecap="round" strokeLinejoin="round" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
                              </svg>
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      </div>
                    </div>

                    {/* Code Snippet */}
                    <pre className="p-3.5 bg-zinc-950 rounded-xl text-xs font-mono text-zinc-300 overflow-x-auto border border-zinc-800/80 max-h-72 leading-relaxed">
                      <code>{result.content}</code>
                    </pre>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Phase 7: AI Code Assistant (RAG Grounded Q&A) */}
        <div id="ai-assistant" className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6 shadow-2xl backdrop-blur-sm space-y-6">
          {/* Header */}
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <div className="h-7 w-7 rounded-lg bg-pink-500/10 border border-pink-500/20 flex items-center justify-center text-pink-400">
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z" />
                  </svg>
                </div>
                <h2 className="text-lg font-semibold text-white">
                  Phase 7: AI Code Assistant (RAG Grounded Q&amp;A)
                </h2>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-pink-500/10 text-pink-400 border border-pink-500/20 font-medium">
                  RAG Pipeline Active
                </span>
              </div>
              <p className="text-xs text-zinc-400">
                Natural-language codebase Q&amp;A grounded strictly in AST code chunks with structured source citations.
              </p>
            </div>

            {/* Provider Selector & Clear Chat */}
            <div className="flex items-center gap-2 flex-wrap">
              <div className="flex items-center gap-1.5 p-1 bg-zinc-950 rounded-xl border border-zinc-800 text-xs">
                <span className="text-zinc-500 px-2 font-medium">Provider:</span>
                {["gemini", "openai", "ollama"].map((provKey) => {
                  const provInfo = providersList.find((p) => p.provider === provKey);
                  const isAvail = provInfo?.is_available || false;
                  const isSelected = selectedProvider === provKey;

                  return (
                    <button
                      key={provKey}
                      type="button"
                      onClick={() => setSelectedProvider(provKey)}
                      disabled={!isAvail && providersList.length > 0}
                      title={
                        isAvail
                          ? `${provKey.toUpperCase()} active (${provInfo?.model})`
                          : `${provKey.toUpperCase()} not configured. Set API key in backend/.env`
                      }
                      className={`px-3 py-1 rounded-lg text-xs font-medium transition-all flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed ${
                        isSelected
                          ? "bg-indigo-600 text-white shadow-sm"
                          : isAvail
                          ? "text-zinc-300 hover:text-white hover:bg-zinc-800"
                          : "text-zinc-600 opacity-60"
                      }`}
                    >
                      <span
                        className={`w-1.5 h-1.5 rounded-full ${
                          isAvail
                            ? "bg-emerald-400"
                            : provInfo?.configured
                            ? "bg-amber-400"
                            : "bg-zinc-600"
                        }`}
                      />
                      <span className="capitalize">{provKey}</span>
                      {!isAvail && providersList.length > 0 && (
                        <span className="text-[9px] text-zinc-500 uppercase">(setup)</span>
                      )}
                    </button>
                  );
                })}
              </div>

              {chatMessages.length > 0 && (
                <button
                  type="button"
                  onClick={handleClearChat}
                  className="px-3 py-1.5 rounded-xl bg-zinc-800/80 hover:bg-zinc-800 text-xs text-zinc-300 hover:text-white transition-colors border border-zinc-700/50 cursor-pointer flex items-center gap-1.5"
                  title="Clear conversation history"
                >
                  <svg className="w-3.5 h-3.5 text-zinc-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                  </svg>
                  <span>Clear Chat</span>
                </button>
              )}
            </div>
          </div>

          {/* Controls Bar */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 p-3.5 rounded-xl bg-zinc-950/70 border border-zinc-800/80 text-xs">
            {/* Repository Target Selector */}
            <div className="space-y-1">
              <label className="text-[11px] text-zinc-400 font-medium block">
                Target Repository:
              </label>
              <select
                value={chatRepoId || ""}
                onChange={(e) => setChatRepoId(Number(e.target.value))}
                className="w-full px-3 py-2 bg-zinc-900 border border-zinc-800 rounded-lg text-xs text-zinc-200 focus:outline-none focus:ring-2 focus:ring-pink-500/50 cursor-pointer"
              >
                {repositories.length === 0 ? (
                  <option value="">No repositories imported yet</option>
                ) : (
                  repositories.map((repo) => (
                    <option key={repo.id} value={repo.id}>
                      {repo.owner}/{repo.name} ({repo.chunk_count || 0} chunks, {repo.embedding_count || 0} vectors)
                    </option>
                  ))
                )}
              </select>
            </div>

            {/* Model & Active Provider Status */}
            <div className="space-y-1">
              <label className="text-[11px] text-zinc-400 font-medium block">
                Active Provider &amp; Model:
              </label>
              <div className="px-3 py-2 bg-zinc-900 border border-zinc-800 rounded-lg text-xs text-zinc-300 font-mono flex items-center justify-between">
                <span className="capitalize text-white font-medium">{selectedProvider}</span>
                <span className="text-zinc-500 text-[11px]">
                  {providersList.find((p) => p.provider === selectedProvider)?.model || "default"}
                </span>
              </div>
            </div>

            {/* Top-K Retrieval Budget */}
            <div className="space-y-1">
              <label className="text-[11px] text-zinc-400 font-medium block">
                Retrieval Context Budget (top_k):
              </label>
              <select
                value={ragTopK}
                onChange={(e) => setRagTopK(Number(e.target.value))}
                className="w-full px-3 py-2 bg-zinc-900 border border-zinc-800 rounded-lg text-xs text-zinc-200 focus:outline-none focus:ring-2 focus:ring-pink-500/50 cursor-pointer"
              >
                <option value={3}>Top 3 Code Chunks (~1,000 tokens)</option>
                <option value={5}>Top 5 Code Chunks (~2,000 tokens - Default)</option>
                <option value={10}>Top 10 Code Chunks (~4,000 tokens)</option>
              </select>
            </div>
          </div>

          {/* Example Questions */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-zinc-500">Ask suggested question:</span>
            {[
              "Explain the architecture of this repository",
              "How does the core workflow and filtering work?",
              "Which functions handle database or API calls?",
              "Summarize the main functionality of this project",
            ].map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => handleSendChat(undefined, q)}
                disabled={isStreaming || !chatRepoId}
                className="text-xs px-2.5 py-1 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-zinc-400 hover:text-pink-300 transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              >
                &ldquo;{q}&rdquo;
              </button>
            ))}
          </div>

          {/* Chat Messages Container */}
          <div className="min-h-[300px] max-h-[550px] overflow-y-auto space-y-4 p-4 rounded-xl bg-zinc-950 border border-zinc-800/80">
            {chatMessages.length === 0 ? (
              <div className="py-14 text-center space-y-3">
                <div className="w-12 h-12 rounded-2xl bg-zinc-900 border border-zinc-800 mx-auto flex items-center justify-center text-zinc-500">
                  <svg className="w-6 h-6 text-pink-400/80" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.5">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z" />
                  </svg>
                </div>
                <div className="space-y-1">
                  <h4 className="text-sm font-medium text-zinc-200">
                    RepoMind RAG Code Assistant is ready
                  </h4>
                  <p className="text-xs text-zinc-500 max-w-md mx-auto">
                    Select an indexed repository and ask any question about its functions, modules, architecture, or algorithms.
                    Answers are strictly grounded in retrieved AST code chunks with citations.
                  </p>
                </div>
              </div>
            ) : (
              chatMessages.map((msg, idx) => (
                <div key={msg.id} className="space-y-3">
                  {msg.role === "user" ? (
                    /* User Question Bubble */
                    <div className="flex justify-end">
                      <div className="max-w-2xl rounded-2xl bg-indigo-600/20 border border-indigo-500/30 p-3.5 text-xs text-zinc-100 space-y-1">
                        <div className="flex items-center justify-between gap-3 text-[10px] text-indigo-300 font-medium">
                          <span>You</span>
                          <span>{msg.timestamp}</span>
                        </div>
                        <p className="text-sm font-medium leading-relaxed">{msg.content}</p>
                      </div>
                    </div>
                  ) : (
                    /* Assistant Answer Bubble */
                    <div className="flex justify-start">
                      <div className="max-w-3xl w-full rounded-2xl bg-zinc-900/90 border border-zinc-800 p-4 text-xs text-zinc-200 space-y-3 shadow-lg">
                        {/* Assistant Header */}
                        <div className="flex items-center justify-between border-b border-zinc-800/80 pb-2 text-[11px]">
                          <div className="flex items-center gap-2">
                            <span className="w-2 h-2 rounded-full bg-pink-400"></span>
                            <span className="font-semibold text-white">RepoMind Assistant</span>
                            {msg.modelProvider && (
                              <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-300 capitalize">
                                {msg.modelProvider} ({msg.modelName || "configured"})
                              </span>
                            )}
                          </div>
                          {msg.metrics && (
                            <div className="text-[10px] text-zinc-500 font-mono">
                              Retrieval: {msg.metrics.retrieval_ms}ms &bull; Gen: {msg.metrics.generation_ms}ms
                            </div>
                          )}
                        </div>

                        {/* Answer Text */}
                        <div className="prose prose-invert prose-xs max-w-none leading-relaxed text-zinc-200 font-normal whitespace-pre-wrap">
                          {msg.content || (
                            <span className="text-zinc-500 italic flex items-center gap-2">
                              <svg className="animate-spin w-3.5 h-3.5 text-pink-400" fill="none" viewBox="0 0 24 24">
                                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                              </svg>
                              Retrieving AST chunks and generating answer...
                            </span>
                          )}
                          {isStreaming && idx === chatMessages.length - 1 && msg.content && (
                            <span className="inline-block w-1.5 h-3.5 bg-pink-400 ml-1 animate-pulse align-middle" />
                          )}
                        </div>

                        {/* Structured Citations */}
                        {msg.sources && msg.sources.length > 0 && (
                          <div className="pt-3 border-t border-zinc-800/80 space-y-2">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-semibold text-zinc-400 flex items-center gap-1.5">
                                <svg className="w-3.5 h-3.5 text-emerald-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                                  <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                                </svg>
                                Grounded Citations ({msg.sources.length} retrieved chunks)
                              </span>
                              <span className="text-[10px] text-zinc-500 font-mono">
                                Cosine similarity &ge; 0.20
                              </span>
                            </div>

                            <div className="grid grid-cols-1 md:grid-cols-2 gap-2 pt-1">
                              {msg.sources.map((src, srcIdx) => (
                                <div
                                  key={src.chunk_id}
                                  className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 text-[11px] space-y-1.5 hover:border-zinc-700 transition-colors"
                                >
                                  <div className="flex items-center justify-between">
                                    <div className="flex items-center gap-1.5">
                                      <span className="font-bold text-pink-400 font-mono">
                                        [{srcIdx + 1}]
                                      </span>
                                      <span className="font-semibold text-white font-mono truncate max-w-[180px]">
                                        {src.symbol_name || "top-level"}
                                      </span>
                                    </div>
                                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-mono font-semibold">
                                      {Math.round(src.similarity * 100)}% match
                                    </span>
                                  </div>

                                  <div className="flex items-center justify-between text-zinc-400 text-[10px] font-mono">
                                    <span className="truncate max-w-[200px]" title={src.file_path}>
                                      {src.file_path}
                                    </span>
                                    <span>
                                      L{src.start_line}&ndash;L{src.end_line}
                                    </span>
                                  </div>

                                  <div className="pt-1 flex items-center justify-end">
                                    <button
                                      type="button"
                                      onClick={() => handleCopySource(src.chunk_id, `${src.file_path}#L${src.start_line}-L${src.end_line}`)}
                                      className="text-[10px] text-zinc-500 hover:text-zinc-300 font-mono cursor-pointer flex items-center gap-1"
                                    >
                                      {copiedSourceId === src.chunk_id ? (
                                        <span className="text-emerald-400">Copied!</span>
                                      ) : (
                                        <span>Copy citation</span>
                                      )}
                                    </button>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>

          {/* Chat Error Notice */}
          {chatError && (
            <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs flex items-center gap-2">
              <svg className="w-4 h-4 text-rose-400 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <span>{chatError}</span>
            </div>
          )}

          {/* Chat Input Box */}
          <form onSubmit={handleSendChat} className="space-y-2">
            <div className="flex gap-2">
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                disabled={isStreaming || !chatRepoId}
                placeholder="Ask about architecture, functions, database connections, algorithms..."
                className="flex-1 px-4 py-3 bg-zinc-950 border border-zinc-800 rounded-xl text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:ring-2 focus:ring-pink-500/50 focus:border-pink-500 transition-all disabled:opacity-50"
              />

              {isStreaming ? (
                <button
                  type="button"
                  onClick={handleStopGeneration}
                  className="px-5 py-3 bg-rose-600 hover:bg-rose-500 text-white font-medium text-xs rounded-xl transition-all shadow-lg shadow-rose-600/20 flex items-center justify-center gap-1.5 cursor-pointer shrink-0"
                  title="Stop generating response"
                >
                  <span className="w-2.5 h-2.5 bg-white rounded-sm"></span>
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!chatInput.trim() || !chatRepoId}
                  className="px-5 py-3 bg-pink-600 hover:bg-pink-500 disabled:opacity-50 text-white font-medium text-xs rounded-xl transition-all shadow-lg shadow-pink-600/20 flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed shrink-0"
                >
                  <span>Ask AI</span>
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M14 5l7 7m0 0l-7 7m7-7H3" />
                  </svg>
                </button>
              )}
            </div>
          </form>
        </div>

        {/* Backend Diagnostic Details */}
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-white">
                Backend Connection Details
              </h3>
              <p className="text-xs text-zinc-400">
                Monitors real-time communication between Next.js and FastAPI
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => pingBackend(true)}
                className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-xs font-medium text-zinc-200 transition-colors flex items-center gap-1.5 cursor-pointer"
              >
                <svg
                  className="w-3.5 h-3.5"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
                  />
                </svg>
                Ping Health Check
              </button>
              <a
                href={`${apiUrl}/api/health`}
                target="_blank"
                rel="noreferrer"
                className="px-3 py-1.5 rounded-lg bg-zinc-800/50 hover:bg-zinc-800 text-xs font-medium text-zinc-400 hover:text-zinc-200 border border-zinc-700/50 transition-colors"
              >
                Open /api/health
              </a>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-zinc-950 border border-zinc-800/80">
              <span className="text-zinc-500 block mb-1">Target Endpoint</span>
              <span className="font-mono text-zinc-300">
                {apiUrl}/api/health
              </span>
            </div>
            <div className="p-3 rounded-xl bg-zinc-950 border border-zinc-800/80">
              <span className="text-zinc-500 block mb-1">Service Identity</span>
              <span className="font-mono text-zinc-300">
                {health?.service || "RepoMind Backend"}
              </span>
            </div>
            <div className="p-3 rounded-xl bg-zinc-950 border border-zinc-800/80">
              <span className="text-zinc-500 block mb-1">Last Checked</span>
              <span className="text-zinc-300">
                {lastChecked ? lastChecked.toLocaleTimeString() : "Never"}
              </span>
            </div>
          </div>

          {backendError && (
            <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs space-y-2">
              <div className="flex items-center gap-2 font-semibold">
                <svg
                  className="w-4 h-4 text-rose-400"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
                  />
                </svg>
                <span>Backend Connection Unavailable ({backendError})</span>
              </div>
              <p className="text-zinc-400 leading-relaxed">
                FastAPI backend is currently offline. Start the backend by running:
              </p>
              <code className="block p-2 rounded bg-zinc-950 text-indigo-300 font-mono text-[11px]">
                cd backend; .\venv\Scripts\Activate.ps1; uvicorn app.main:app
                --reload --port 8000
              </code>
            </div>
          )}
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-zinc-800/80 bg-zinc-950 py-6 text-center text-xs text-zinc-500">
        <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>RepoMind – AI-Powered GitHub Repository Intelligence</span>
          <div className="flex items-center gap-4">
            <span>FastAPI</span>
            <span>&bull;</span>
            <span>Next.js 16</span>
            <span>&bull;</span>
            <span>PostgreSQL pgvector</span>
            <span>&bull;</span>
            <span>Shallow Git Ingestion</span>
            <span>&bull;</span>
            <span>Tree-sitter AST</span>
            <span>&bull;</span>
            <span>384d pgvector Embeddings</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
