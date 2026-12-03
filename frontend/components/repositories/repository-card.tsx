"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import {
  BracesIcon,
  ExternalLinkIcon,
  GitBranchIcon,
  RefreshCwIcon,
  SearchIcon,
  SparklesIcon,
  WaypointsIcon,
} from "@/components/icons";
import { Button, buttonClasses, Spinner } from "@/components/ui/button";
import { Alert } from "@/components/ui/feedback";
import { Card } from "@/components/ui/layout";
import { formatDateTime, formatNumber, languageName } from "@/lib/format";
import {
  activeEmbeddings,
  fileProgress,
  fullName,
  indexStage,
  isParseable,
  isSearchable,
  setupNotice,
} from "@/lib/repositories";
import type { Repository } from "@/lib/types";
import { useChat } from "@/providers/chat-provider";
import { useSearch } from "@/providers/search-provider";
import { useWorkspace } from "@/providers/workspace-provider";
import { StageBadge } from "./stage-badge";

function Metric({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-muted">{label}</dt>
      <dd className="mt-0.5 text-sm font-semibold tabular-nums text-ink">{value}</dd>
    </div>
  );
}

export function RepositoryCard({ repository, embeddedAt }: { repository: Repository; embeddedAt: string | null }) {
  const router = useRouter();
  const { operations, parseRepository, embedRepository } = useWorkspace();
  const { selectRepository: selectForSearch } = useSearch();
  const { selectRepository: selectForChat } = useChat();
  const [confirmingReparse, setConfirmingReparse] = useState(false);
  const operation = operations[repository.id];
  const busy = operation?.running;
  const storedEmbeddings = repository.embedding_count ?? 0;
  const embeddings = activeEmbeddings(repository);
  const searchable = isSearchable(repository);
  const parseable = isParseable(repository);
  const parsed = repository.chunk_count > 0;
  const unsupported = indexStage(repository) === "unsupported";
  const notice = setupNotice(repository);
  const progress = fileProgress(repository);
  const name = fullName(repository);

  const parse = () => {
    // Re-parsing replaces chunks, which also removes their embeddings (from any model).
    if (storedEmbeddings > 0 && !confirmingReparse) {
      setConfirmingReparse(true);
      return;
    }
    setConfirmingReparse(false);
    void parseRepository(repository.id);
  };

  return (
    <Card className="overflow-hidden">
      <article aria-label={name}>
        <div className="grid gap-4 p-5 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-start">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="min-w-0 break-all text-[15px] font-semibold text-ink">
                <span className="font-normal text-muted">{repository.owner}/</span>
                {repository.name}
              </h3>
              <StageBadge repository={repository} />
            </div>
            <p className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-muted">
              <span className="inline-flex items-center gap-1">
                <GitBranchIcon className="size-3.5" />
                <span className="sr-only">Default branch</span>
                <span className="font-mono">{repository.default_branch}</span>
              </span>
              {progress && <span>Files: {progress}</span>}
              <a
                href={repository.github_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded text-primary hover:underline"
              >
                Open on GitHub
                <ExternalLinkIcon className="size-3.5" />
              </a>
            </p>
          </div>
          <dl className="grid grid-cols-3 gap-x-8 lg:text-right">
            <Metric label="Discovered files" value={formatNumber(repository.file_count)} />
            <Metric label="Chunks" value={formatNumber(repository.chunk_count)} />
            <Metric
              label="Embeddings"
              value={
                <>
                  {formatNumber(embeddings)}
                  {storedEmbeddings > embeddings && (
                    <span className="block text-xs font-normal text-muted">
                      +{formatNumber(storedEmbeddings - embeddings)} other model
                    </span>
                  )}
                </>
              }
            />
          </dl>
        </div>

        {unsupported && notice && (
          <div className="border-t border-line p-4">
            <Alert title={notice.title}>{notice.detail}</Alert>
          </div>
        )}

        <div className="flex flex-col gap-3 border-t border-line bg-canvas px-5 py-3 xl:flex-row xl:items-center xl:justify-between">
          <p className="text-xs text-muted">
            Imported {formatDateTime(repository.created_at)}
            {embeddedAt
              ? ` · Last embedded ${formatDateTime(embeddedAt)}`
              : repository.updated_at !== repository.created_at
                ? ` · Updated ${formatDateTime(repository.updated_at)}`
                : ""}
          </p>
          <div className="flex flex-wrap gap-2">
            <Button
              variant={parsed || !parseable ? "secondary" : "primary"}
              size="sm"
              icon={parsed ? RefreshCwIcon : BracesIcon}
              loading={busy === "parse"}
              disabled={busy !== undefined || !parseable}
              onClick={parse}
              title={parseable ? "Parse source files into code chunks with Tree-sitter" : notice?.detail}
            >
              {busy === "parse" ? "Parsing…" : parsed ? "Re-parse" : "Parse code"}
            </Button>
            <Button
              variant={parsed && !searchable ? "primary" : "secondary"}
              size="sm"
              icon={WaypointsIcon}
              loading={busy === "embed"}
              disabled={busy !== undefined || !parsed}
              onClick={() => void embedRepository(repository.id)}
              title={parsed ? "Generate vector embeddings for all chunks" : parseable ? "Parse the code first" : notice?.detail}
            >
              {busy === "embed" ? "Embedding…" : embeddings > 0 ? "Re-embed" : "Generate embeddings"}
            </Button>
            <Button
              variant="secondary"
              size="sm"
              icon={SearchIcon}
              disabled={!searchable}
              title={searchable ? "Semantic search in this repository" : notice?.detail}
              onClick={() => {
                selectForSearch(repository.id);
                router.push("/search");
              }}
            >
              Search
            </Button>
            <Button
              variant="secondary"
              size="sm"
              icon={SparklesIcon}
              disabled={!searchable}
              title={searchable ? "Ask questions about this repository" : notice?.detail}
              onClick={() => {
                selectForChat(repository.id);
                router.push("/assistant");
              }}
            >
              Ask AI
            </Button>
          </div>
        </div>

        {confirmingReparse && (
          <div className="border-t border-line p-4">
            <Alert
              tone="warning"
              title="Re-parse this repository?"
              action={
                <div className="flex gap-2">
                  <button type="button" className={buttonClasses("secondary", "sm")} onClick={() => setConfirmingReparse(false)}>
                    Cancel
                  </button>
                  <button type="button" className={buttonClasses("primary", "sm")} onClick={parse}>
                    Re-parse
                  </button>
                </div>
              }
            >
              Its chunks are replaced and the existing embeddings are removed. You will need to generate embeddings again
              before searching or asking questions.
            </Alert>
          </div>
        )}

        {busy && (
          <div role="status" className="flex items-center gap-3 border-t border-line bg-primary-soft px-5 py-3 text-[13px] text-ink-soft">
            <Spinner className="size-4 text-primary" />
            {busy === "parse"
              ? "Cloning and parsing with Tree-sitter. This can take 20–60 seconds."
              : "Encoding code chunks into vector embeddings."}
          </div>
        )}

        {(operation?.parseError || operation?.embedError || operation?.parseResult || operation?.embedResult) && (
          <div className="space-y-3 border-t border-line p-4">
            {operation.parseError && (
              <Alert tone="error" title="Parsing failed">
                {operation.parseError}
              </Alert>
            )}
            {operation.embedError && (
              <Alert tone="error" title="Embedding generation failed">
                {operation.embedError}
              </Alert>
            )}
            {operation.parseResult && (
              <Alert
                tone={operation.parseResult.chunks_created > 0 ? "success" : "warning"}
                title={operation.parseResult.chunks_created > 0 ? "Parsing complete" : "Parsing produced no code chunks"}
              >
                {formatNumber(operation.parseResult.files_parsed)} files parsed ·{" "}
                {formatNumber(operation.parseResult.chunks_created)} chunks created ·{" "}
                {formatNumber(operation.parseResult.skipped_files)} files skipped · Languages:{" "}
                {operation.parseResult.supported_languages.map(languageName).join(", ") || "none"}
              </Alert>
            )}
            {operation.embedResult && (
              <Alert tone="success" title="Embeddings generated">
                {formatNumber(operation.embedResult.chunks_embedded)} of{" "}
                {formatNumber(operation.embedResult.total_chunks)} chunks · Model{" "}
                <span className="font-mono">{operation.embedResult.model_name}</span> ·{" "}
                {operation.embedResult.dimension} dimensions · Status: {operation.embedResult.status}
              </Alert>
            )}
          </div>
        )}
      </article>
    </Card>
  );
}
