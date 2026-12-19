"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { apiJson, errorMessage, postJson } from "@/lib/api";
import type {
  EmbedResult,
  HealthResponse,
  ImportResult,
  ParseResult,
  ProviderInfo,
  ProvidersResponse,
  Repository,
} from "@/lib/types";

const HEALTH_INTERVAL_MS = 30_000;

export type Connection = "checking" | "online" | "offline";

export interface BackendState {
  connection: Connection;
  service: string | null;
  latency: number | null;
  error: string | null;
  lastChecked: number | null;
}

export interface RepositoryOperation {
  running?: "parse" | "embed";
  parseResult?: ParseResult;
  parseError?: string;
  embedResult?: EmbedResult;
  embedError?: string;
  /** Increases after each successful run so cached details are reloaded. */
  version: number;
}

interface ImportState {
  running: boolean;
  result: ImportResult | null;
  error: string | null;
}

interface Workspace {
  backend: BackendState;
  checkBackend: () => Promise<void>;
  repositories: Repository[];
  repositoriesStatus: "loading" | "ready" | "error";
  repositoriesError: string | null;
  refreshRepositories: () => Promise<void>;
  providers: ProviderInfo[];
  activeProvider: string | null;
  refreshProviders: () => Promise<void>;
  importState: ImportState;
  importRepository: (url: string, branch: string) => Promise<void>;
  operations: Record<number, RepositoryOperation>;
  parseRepository: (id: number) => Promise<void>;
  embedRepository: (id: number) => Promise<void>;
  /** Increases after each successful import. */
  importVersion: number;
}

const WorkspaceContext = createContext<Workspace | null>(null);

export function useWorkspace(): Workspace {
  const context = useContext(WorkspaceContext);
  if (!context) throw new Error("useWorkspace must be used inside WorkspaceProvider");
  return context;
}

export function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const [backend, setBackend] = useState<BackendState>({
    connection: "checking",
    service: null,
    latency: null,
    error: null,
    lastChecked: null,
  });
  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [repositoriesStatus, setRepositoriesStatus] = useState<Workspace["repositoriesStatus"]>("loading");
  const [repositoriesError, setRepositoriesError] = useState<string | null>(null);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [activeProvider, setActiveProvider] = useState<string | null>(null);
  const [importState, setImportState] = useState<ImportState>({ running: false, result: null, error: null });
  const [importVersion, setImportVersion] = useState(0);
  const [operations, setOperations] = useState<Record<number, RepositoryOperation>>({});
  const running = useRef(new Set<number>());
  const hasRepositories = useRef(false);
  const hasProviders = useRef(false);
  const connectionRef = useRef<Connection>("checking");

  const refreshRepositories = useCallback(async () => {
    try {
      const data = await apiJson<Repository[]>("/api/repositories");
      hasRepositories.current = true;
      setRepositories(data);
      setRepositoriesStatus("ready");
      setRepositoriesError(null);
    } catch (error) {
      // Keep showing the last good list if a later refresh fails.
      if (!hasRepositories.current) setRepositoriesStatus("error");
      setRepositoriesError(errorMessage(error, "Could not load repositories."));
    }
  }, []);

  const refreshProviders = useCallback(async () => {
    try {
      const data = await apiJson<ProvidersResponse>("/api/llm/providers");
      hasProviders.current = true;
      setProviders(data.providers ?? []);
      setActiveProvider(data.active_provider || null);
    } catch {
      // The backend status indicator already reports connectivity problems.
    }
  }, []);

  const runHealthCheck = useCallback(async () => {
    const started = performance.now();
    const wasOffline = connectionRef.current === "offline";
    try {
      const data = await apiJson<HealthResponse>("/api/health");
      const nextConnection: Connection = data.status === "healthy" ? "online" : "offline";
      connectionRef.current = nextConnection;
      setBackend({
        connection: nextConnection,
        service: data.service,
        latency: Math.round(performance.now() - started),
        error: data.status === "healthy" ? null : `Backend reported status "${data.status}".`,
        lastChecked: Date.now(),
      });
      if (nextConnection === "online") {
        if (!hasRepositories.current || wasOffline) void refreshRepositories();
        if (!hasProviders.current || wasOffline) void refreshProviders();
      }
    } catch (error) {
      connectionRef.current = "offline";
      setBackend({
        connection: "offline",
        service: null,
        latency: null,
        error: errorMessage(error, "Unable to connect to the backend."),
        lastChecked: Date.now(),
      });
      if (!hasRepositories.current) {
        setRepositoriesStatus("error");
        setRepositoriesError(errorMessage(error, "Unable to connect to the backend."));
      }
    }
  }, [refreshProviders, refreshRepositories]);

  const checkBackend = useCallback(async () => {
    setBackend((previous) => ({ ...previous, connection: "checking" }));
    await runHealthCheck();
  }, [runHealthCheck]);

  useEffect(() => {
    const first = window.setTimeout(() => void runHealthCheck(), 0);
    const interval = window.setInterval(() => void runHealthCheck(), HEALTH_INTERVAL_MS);
    return () => {
      window.clearTimeout(first);
      window.clearInterval(interval);
    };
  }, [runHealthCheck]);

  const importRepository = useCallback(
    async (url: string, branch: string) => {
      setImportState({ running: true, result: null, error: null });
      try {
        const result = await apiJson<ImportResult>(
          "/api/repositories/import",
          postJson({ github_url: url.trim(), branch: branch.trim() || "main" }),
        );
        setImportState({ running: false, result, error: null });
        // A re-import replaces files, chunks and embeddings: drop results from earlier runs.
        setOperations((previous) => {
          const id = result.repository.id;
          return previous[id] ? { ...previous, [id]: { version: previous[id].version + 1 } } : previous;
        });
        setImportVersion((version) => version + 1);
        await refreshRepositories();
      } catch (error) {
        setImportState({
          running: false,
          result: null,
          error: errorMessage(error, "Failed to import the GitHub repository."),
        });
      }
    },
    [refreshRepositories],
  );

  const runOperation = useCallback(
    async (id: number, kind: "parse" | "embed") => {
      if (running.current.has(id)) return;
      running.current.add(id);
      const update = (change: (operation: RepositoryOperation) => RepositoryOperation) =>
        setOperations((previous) => ({ ...previous, [id]: change(previous[id] ?? { version: 0 }) }));

      update((operation) => ({
        ...operation,
        running: kind,
        ...(kind === "parse"
          ? // Re-parsing replaces chunks, so an earlier embedding summary no longer applies.
            { parseError: undefined, parseResult: undefined, embedResult: undefined, embedError: undefined }
          : { embedError: undefined, embedResult: undefined }),
      }));

      try {
        if (kind === "parse") {
          const result = await apiJson<ParseResult>(`/api/repositories/${id}/parse`, { method: "POST" });
          update((operation) => ({ ...operation, parseResult: result, version: operation.version + 1 }));
        } else {
          const result = await apiJson<EmbedResult>(`/api/repositories/${id}/embed`, postJson({}));
          update((operation) => ({ ...operation, embedResult: result, version: operation.version + 1 }));
        }
        await refreshRepositories();
      } catch (error) {
        const message = errorMessage(error, kind === "parse" ? "Parsing failed." : "Embedding generation failed.");
        update((operation) => ({
          ...operation,
          ...(kind === "parse" ? { parseError: message } : { embedError: message }),
        }));
      } finally {
        running.current.delete(id);
        update((operation) => ({ ...operation, running: undefined }));
      }
    },
    [refreshRepositories],
  );

  const parseRepository = useCallback((id: number) => runOperation(id, "parse"), [runOperation]);
  const embedRepository = useCallback((id: number) => runOperation(id, "embed"), [runOperation]);

  const value = useMemo<Workspace>(
    () => ({
      backend,
      checkBackend,
      repositories,
      repositoriesStatus,
      repositoriesError,
      refreshRepositories,
      providers,
      activeProvider,
      refreshProviders,
      importState,
      importRepository,
      operations,
      parseRepository,
      embedRepository,
      importVersion,
    }),
    [
      backend,
      checkBackend,
      repositories,
      repositoriesStatus,
      repositoriesError,
      refreshRepositories,
      providers,
      activeProvider,
      refreshProviders,
      importState,
      importRepository,
      operations,
      parseRepository,
      embedRepository,
      importVersion,
    ],
  );

  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}
