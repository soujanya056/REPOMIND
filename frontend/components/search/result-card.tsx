import { CodeLines } from "@/components/code/code-block";
import { EyeIcon, FileCodeIcon } from "@/components/icons";
import { Badge } from "@/components/ui/feedback";
import { Card } from "@/components/ui/layout";
import { CopyButton } from "@/components/ui/copy-button";
import { formatPercent, languageName } from "@/lib/format";
import type { SearchResult } from "@/lib/types";

const PREVIEW_LINES = 10;

/** Cosine similarity as a number plus a proportional meter. */
export function Similarity({ value }: { value: number }) {
  return (
    <div className="w-28 shrink-0" title="Cosine similarity between your query and this chunk">
      <p className="text-right text-xs text-muted">
        <span className="text-sm font-semibold tabular-nums text-ink">{formatPercent(value)}</span> similar
      </p>
      <div aria-hidden="true" className="mt-1 h-1.5 overflow-hidden rounded-full bg-primary-soft">
        <div className="h-full rounded-full bg-primary" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      </div>
    </div>
  );
}

export function ResultCard({ result, rank, onInspect }: { result: SearchResult; rank: number; onInspect: () => void }) {
  const totalLines = result.content.split("\n").length;
  const hidden = totalLines - PREVIEW_LINES;

  return (
    <Card className="overflow-hidden transition-colors hover:border-primary-line">
      <article>
        <div className="flex items-start gap-3 p-4">
          <span className="mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-md border border-line bg-canvas font-mono text-xs text-muted">
            {rank}
          </span>
          <div className="min-w-0 flex-1">
            <h3>
              <button
                type="button"
                onClick={onInspect}
                className="max-w-full rounded text-left font-mono text-sm font-semibold text-ink hover:text-primary"
              >
                <span className="break-all">{result.symbol_name || "module"}</span>
              </button>
            </h3>
            <p className="mt-1 flex items-start gap-1.5 text-[13px] text-muted">
              <FileCodeIcon className="mt-0.5 size-3.5" />
              <span className="min-w-0 break-all font-mono">{result.file_path}</span>
            </p>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              {result.language && <Badge>{languageName(result.language)}</Badge>}
              <span className="text-xs text-muted">
                Lines {result.start_line}–{result.end_line}
              </span>
            </div>
          </div>
          <Similarity value={result.similarity} />
        </div>

        {/* The preview is a pointer shortcut; keyboard users have the buttons. */}
        <div onClick={onInspect} className="cursor-pointer border-y border-line">
          <CodeLines
            code={result.content}
            language={result.language}
            startLine={result.start_line}
            maxLines={PREVIEW_LINES}
          />
        </div>

        <div className="flex items-center justify-between gap-2 px-3 py-2">
          <button
            type="button"
            onClick={onInspect}
            className="inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs font-medium text-primary hover:bg-primary-soft"
          >
            <EyeIcon className="size-3.5" />
            {hidden > 0 ? `Inspect code (${hidden} more ${hidden === 1 ? "line" : "lines"})` : "Inspect code"}
          </button>
          <CopyButton text={result.content} label="Copy code" />
        </div>
      </article>
    </Card>
  );
}
