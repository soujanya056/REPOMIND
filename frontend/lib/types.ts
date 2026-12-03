/** Response and request shapes of the FastAPI backend (backend/app/schemas). */

export interface HealthResponse {
  status: string;
  service: string;
}

export interface DatabaseHealthResponse {
  status: string;
  database: string;
  result: number | null;
  error: string | null;
}

export interface Repository {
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
  /** Embeddings from every model. */
  embedding_count?: number;
  /* Null or missing means the backend did not report it, which is not zero. */
  files_supported?: number | null;
  files_parsed?: number | null;
  files_indexed?: number | null;
  active_embedding_count?: number | null;
}

export interface RepositoryFile {
  id: number;
  file_path: string;
  language: string | null;
  file_size: number;
}

export interface ImportResult {
  success: boolean;
  message: string;
  repository: Repository;
  files_imported: number;
  languages: Record<string, number>;
}

export interface ParseResult {
  repository_id: number;
  repository_name: string;
  files_parsed: number;
  chunks_created: number;
  supported_languages: string[];
  skipped_files: number;
}

export interface EmbedResult {
  repository_id: number;
  repository_name: string;
  model_name: string;
  dimension: number;
  chunks_embedded: number;
  total_chunks: number;
  status: string;
}

export interface CodeChunk {
  id: number;
  file_id: number;
  file_path: string | null;
  language: string | null;
  symbol_name: string | null;
  start_line: number;
  end_line: number;
  content: string;
  created_at: string;
}

export interface ChunksPage {
  total: number;
  repository_id: number;
  chunks: CodeChunk[];
}

export interface EmbeddingsPage {
  total: number;
  repository_id: number;
  embeddings: { model_name: string; created_at: string }[];
}

export interface SourceCitation {
  chunk_id: number;
  file_path: string;
  symbol_name: string | null;
  language: string | null;
  start_line: number;
  end_line: number;
  similarity: number;
}

export interface SearchResult extends SourceCitation {
  content: string;
}

export interface SearchResponse {
  repository_id: number;
  repository_name: string;
  query: string;
  model_name: string;
  threshold: number;
  results: SearchResult[];
  total_results: number;
  message?: string | null;
}

export interface ProviderInfo {
  provider: string;
  model: string;
  configured: boolean;
  is_available: boolean;
  is_active: boolean;
  error?: string | null;
}

export interface ProvidersResponse {
  active_provider: string;
  providers: ProviderInfo[];
}

export interface AnswerMetrics {
  retrieval_ms?: number;
  generation_ms?: number;
  total_chunks_retrieved?: number;
  is_broad_query?: boolean;
  similarity_threshold?: number | null;
  top_similarity?: number | null;
  fallback_applied?: boolean;
  readme_included?: boolean;
  history_messages_dropped?: number;
}

export type ChatStreamEvent =
  | { type: "start"; model_provider: string; model_name: string }
  | { type: "token"; content: string }
  | {
      type: "done";
      sources: SourceCitation[];
      metrics?: AnswerMetrics;
      model_provider?: string;
      model_name?: string;
    }
  | { type: "error"; message?: string; provider?: string };
