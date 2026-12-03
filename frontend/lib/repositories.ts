import type { Repository, SourceCitation } from "./types";

export type IndexStage = "empty" | "unsupported" | "imported" | "parsed" | "partial" | "ready";

/** Embeddings that search can use. An older backend reports only the all-model count. */
export function activeEmbeddings(repository: Repository): number {
  return repository.active_embedding_count ?? repository.embedding_count ?? 0;
}

/**
 * Indexing progress, derived from the counts the backend reads from stored rows.
 * The stored repository status is deliberately not consulted.
 */
export function indexStage(repository: Repository): IndexStage {
  if (repository.file_count === 0) return "empty";
  if (repository.chunk_count === 0) return repository.files_supported === 0 ? "unsupported" : "imported";
  const embeddings = activeEmbeddings(repository);
  if (embeddings === 0) return "parsed";
  return embeddings < repository.chunk_count ? "partial" : "ready";
}

export const STAGE_LABEL: Record<IndexStage, string> = {
  empty: "No files",
  unsupported: "No supported files",
  imported: "Needs parsing",
  parsed: "Needs embeddings",
  partial: "Partially embedded",
  ready: "Ready",
};

export function isSearchable(repository: Repository): boolean {
  return activeEmbeddings(repository) > 0;
}

/** False when parsing could never produce a code chunk. */
export function isParseable(repository: Repository): boolean {
  const stage = indexStage(repository);
  return stage !== "empty" && stage !== "unsupported";
}

/** Why a repository cannot be searched or asked about yet, or null when it can. */
export function setupNotice(repository: Repository): { title: string; detail: string } | null {
  const stage = indexStage(repository);
  if (stage === "ready" || stage === "partial") return null;
  if (stage === "empty") {
    return {
      title: "No files were discovered",
      detail: "There is nothing to parse or search. Re-import the repository to check it again.",
    };
  }
  if (stage === "unsupported") {
    const files = repository.file_count;
    const subject = files === 1 ? "The only discovered file is not" : `None of the ${files} discovered files are`;
    return {
      title: "No supported files",
      detail: `${subject} Python, JavaScript or TypeScript, so parsing, embedding, Search and Ask AI are unavailable. Other formats, including Jupyter notebooks, are not parsed yet.`,
    };
  }
  if (stage === "imported") {
    return {
      title: "This repository needs parsing",
      detail: "It has no code chunks yet. Parse the code, then generate embeddings.",
    };
  }
  return (repository.embedding_count ?? 0) > 0
    ? {
        title: "No embeddings for the active model",
        detail: "Its embeddings come from another model. Generate embeddings again before searching or asking questions.",
      }
    : {
        title: "This repository has no embeddings yet",
        detail: "Generate embeddings before searching or asking questions about it.",
      };
}

/** One line describing how far the discovered files got, or null if unreported. */
export function fileProgress(repository: Repository): string | null {
  const { files_supported: supported, files_parsed: parsed, files_indexed: indexed } = repository;
  if (supported == null || parsed == null || indexed == null) return null;
  if (repository.chunk_count > 0 && parsed < supported) {
    return `${parsed} of ${supported} supported files produced chunks · ${indexed} indexed`;
  }
  return `${supported} supported · ${parsed} parsed · ${indexed} indexed`;
}

export interface DashboardTotals {
  repositories: number;
  discoveredFiles: number;
  supportedFiles: number | null;
  parsedFiles: number | null;
  indexedFiles: number | null;
  chunks: number;
  activeEmbeddings: number | null;
  otherModelEmbeddings: number | null;
}

/** Dashboard figures. A total is null when any repository did not report it. */
export function dashboardTotals(repositories: Repository[]): DashboardTotals {
  const sum = (value: (repository: Repository) => number) =>
    repositories.reduce((total, repository) => total + value(repository), 0);
  const reported = (value: (repository: Repository) => number | null | undefined) =>
    repositories.every((repository) => value(repository) != null)
      ? sum((repository) => value(repository) as number)
      : null;
  const active = reported((repository) => repository.active_embedding_count);
  return {
    repositories: repositories.length,
    discoveredFiles: sum((repository) => repository.file_count),
    supportedFiles: reported((repository) => repository.files_supported),
    parsedFiles: reported((repository) => repository.files_parsed),
    indexedFiles: reported((repository) => repository.files_indexed),
    chunks: sum((repository) => repository.chunk_count),
    activeEmbeddings: active,
    otherModelEmbeddings: active === null ? null : sum((repository) => repository.embedding_count ?? 0) - active,
  };
}

export function fullName(repository: Repository): string {
  return `${repository.owner}/${repository.name}`;
}

/** Keep the user's choice while it exists; otherwise prefer a repository with embeddings. */
export function resolveRepositoryId(repositories: Repository[], chosen: number | null): number | null {
  if (chosen !== null && repositories.some((repository) => repository.id === chosen)) return chosen;
  return (repositories.find(isSearchable) ?? repositories[0])?.id ?? null;
}

const encodePath = (path: string) => path.split("/").map(encodeURIComponent).join("/");

export function githubFileUrl(
  repository: Repository,
  source: Pick<SourceCitation, "file_path" | "start_line" | "end_line">,
): string {
  const base = repository.github_url.replace(/\/$/, "");
  return `${base}/blob/${encodePath(repository.default_branch)}/${encodePath(source.file_path)}#L${source.start_line}-L${source.end_line}`;
}

export function reference(source: Pick<SourceCitation, "file_path" | "start_line" | "end_line">): string {
  return `${source.file_path}#L${source.start_line}-L${source.end_line}`;
}

export function fileExtension(path: string): string {
  const name = path.slice(path.lastIndexOf("/") + 1);
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot).toLowerCase() : "(none)";
}
