import { memo } from "react";
import { ExternalLinkIcon, InfoIcon, RefreshCwIcon, SparklesIcon, SquareIcon } from "@/components/icons";
import { Markdown } from "@/components/markdown/markdown";
import { Button, Spinner } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { Alert, Badge } from "@/components/ui/feedback";
import { formatDuration, formatPercent, formatTime } from "@/lib/format";
import { githubFileUrl, reference } from "@/lib/repositories";
import type { Repository, SourceCitation } from "@/lib/types";
import type { ChatMessage } from "@/providers/chat-provider";

interface Props {
  message: ChatMessage;
  repository?: Repository;
  /** chunk_id of the source open in the inspector, if it belongs to this message. */
  activeChunkId: number | null;
  onInspect: (messageId: string, index: number) => void;
  /** Provided on the latest answer when it can be asked again. */
  onRetry?: () => void;
}

function Sources({
  sources,
  repository,
  activeChunkId,
  onInspect,
}: {
  sources: SourceCitation[];
  repository?: Repository;
  activeChunkId: number | null;
  onInspect: (index: number) => void;
}) {
  return (
    <div className="rounded-xl border border-line bg-surface">
      <h3 className="border-b border-line px-3 py-2 text-xs font-semibold text-ink">
        Sources <span className="font-normal text-muted">· {sources.length} retrieved code chunks</span>
      </h3>
      <ol className="divide-y divide-line">
        {sources.map((source, index) => (
          <li
            key={source.chunk_id}
            className={`flex items-center gap-1 pr-2 ${activeChunkId === source.chunk_id ? "bg-primary-soft" : ""}`}
          >
            <button
              type="button"
              onClick={() => onInspect(index)}
              aria-pressed={activeChunkId === source.chunk_id}
              className="flex min-w-0 flex-1 items-center gap-2.5 px-3 py-2 text-left hover:bg-primary-soft/60"
            >
              <span className="flex size-5 shrink-0 items-center justify-center rounded border border-primary-line bg-primary-soft font-mono text-[11px] font-semibold text-primary-hover">
                {index + 1}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block truncate font-mono text-xs font-medium text-ink">
                  {source.symbol_name || "top-level"}
                </span>
                {/* Truncate from the left so the file name stays readable. */}
                <span className="block truncate text-left font-mono text-[11px] text-muted [direction:rtl]">
                  <bdi>
                    {source.file_path}:{source.start_line}–{source.end_line}
                  </bdi>
                </span>
              </span>
              <span className="shrink-0 text-xs tabular-nums text-muted" title="Cosine similarity">
                {formatPercent(source.similarity, 0)}
              </span>
            </button>
            <CopyButton iconOnly label="Copy citation" text={reference(source)} />
            {repository && (
              <a
                href={githubFileUrl(repository, source)}
                target="_blank"
                rel="noreferrer"
                aria-label={`Open ${source.file_path} on GitHub`}
                title="Open on GitHub (current branch head)"
                className="rounded-md p-1.5 text-muted hover:bg-subtle hover:text-ink"
              >
                <ExternalLinkIcon className="size-3.5" />
              </a>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}

/** What the backend reported about how this answer was retrieved. */
function Details({ message }: { message: ChatMessage }) {
  const { metrics } = message;
  if (!metrics) return null;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-muted">
      {metrics.retrieval_ms !== undefined && <span>Retrieval {formatDuration(metrics.retrieval_ms)}</span>}
      {metrics.generation_ms !== undefined && <span>Generation {formatDuration(metrics.generation_ms)}</span>}
      {typeof metrics.similarity_threshold === "number" && (
        <span>Similarity threshold {formatPercent(metrics.similarity_threshold, 0)}</span>
      )}
      {metrics.fallback_applied && (
        <Badge tone="warn" icon={InfoIcon} title="No chunk passed the usual threshold, so weaker matches were used">
          Weak matches used
        </Badge>
      )}
      {metrics.readme_included && (
        <Badge tone="accent" title="The README was added as context. It is not a numbered source.">
          README included
        </Badge>
      )}
      {metrics.is_broad_query && (
        <Badge title="Repository metadata and file names were added as context. They are not numbered sources.">
          Repository overview used
        </Badge>
      )}
    </div>
  );
}

export const Message = memo(function Message({ message, repository, activeChunkId, onInspect, onRetry }: Props) {
  if (message.role === "user") {
    return (
      <li className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md border border-primary-line bg-primary-soft px-4 py-2.5">
          <span className="sr-only">You asked: </span>
          <p className="whitespace-pre-wrap break-words text-sm leading-6 text-ink">{message.content}</p>
          <p className="mt-0.5 text-right text-[11px] text-muted">{formatTime(message.createdAt)}</p>
        </div>
      </li>
    );
  }

  const streaming = message.status === "streaming";
  const sources = message.sources ?? [];

  return (
    <li className="flex gap-3">
      <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary text-white">
        <SparklesIcon />
      </span>
      <div className="min-w-0 flex-1 space-y-3">
        <div className="flex min-h-8 flex-wrap items-center gap-2">
          <span className="text-sm font-semibold text-ink">RepoMind</span>
          {message.modelProvider && (
            <span className="font-mono text-xs text-muted">
              {message.modelProvider}
              {message.modelName ? ` · ${message.modelName}` : ""}
            </span>
          )}
        </div>

        {message.content && (
          <Markdown
            content={message.content}
            citationCount={sources.length}
            onCite={(index) => onInspect(message.id, index)}
          />
        )}

        {streaming && (
          <p className="flex items-center gap-2 text-[13px] text-muted">
            <Spinner className="size-3.5 text-primary" />
            {message.content ? "Writing…" : "Retrieving code and generating an answer…"}
          </p>
        )}

        {message.status === "stopped" && (
          <p className="flex items-center gap-2 text-[13px] text-muted">
            <SquareIcon className="size-3.5" />
            Generation stopped. This answer is incomplete.
          </p>
        )}

        {message.status === "error" && (
          <Alert
            tone="error"
            title={message.content ? "The answer was interrupted" : "No answer was generated"}
            action={
              onRetry && (
                <Button variant="secondary" size="sm" icon={RefreshCwIcon} onClick={onRetry}>
                  Ask again
                </Button>
              )
            }
          >
            {message.error}
          </Alert>
        )}

        {sources.length > 0 && (
          <Sources
            sources={sources}
            repository={repository}
            activeChunkId={activeChunkId}
            onInspect={(index) => onInspect(message.id, index)}
          />
        )}

        {message.status === "done" && sources.length === 0 && (
          <p className="flex items-center gap-2 text-[13px] text-muted">
            <InfoIcon className="size-3.5" />
            No code sources are attached to this answer.
          </p>
        )}

        {!streaming && (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Details message={message} />
            {message.content && <CopyButton text={message.content} label="Copy answer" />}
          </div>
        )}
      </div>
    </li>
  );
});
