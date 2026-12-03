import { ExternalLinkIcon } from "@/components/icons";
import { buttonClasses } from "@/components/ui/button";
import { Badge } from "@/components/ui/feedback";
import { CopyButton } from "@/components/ui/copy-button";
import { formatPercent, languageName } from "@/lib/format";
import { githubFileUrl, reference } from "@/lib/repositories";
import type { Repository, SourceCitation } from "@/lib/types";
import { CodeLines } from "./code-block";

/** Location, score and (when available) the code of one retrieved chunk. */
export function CodeDetails({
  source,
  content,
  repository,
  children,
}: {
  source: SourceCitation;
  content?: string;
  repository?: Repository;
  /** Shown in place of the code, e.g. while it loads. */
  children?: React.ReactNode;
}) {
  return (
    <div className="space-y-4">
      <div>
        <p className="break-all font-mono text-sm font-semibold text-ink">{source.symbol_name || "top-level"}</p>
        <p className="mt-1 break-all font-mono text-[13px] text-muted">{source.file_path}</p>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          {source.language && <Badge>{languageName(source.language)}</Badge>}
          <Badge>
            Lines {source.start_line}–{source.end_line}
          </Badge>
          <Badge tone="primary">{formatPercent(source.similarity)} similar</Badge>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {repository && (
          <a
            href={githubFileUrl(repository, source)}
            target="_blank"
            rel="noreferrer"
            className={buttonClasses("secondary", "sm")}
            title="Opens the current head of the branch, which may differ from the indexed snapshot"
          >
            <ExternalLinkIcon />
            Open file on GitHub
          </a>
        )}
        <CopyButton text={reference(source)} label="Copy reference" />
        {content !== undefined && <CopyButton text={content} label="Copy code" />}
      </div>

      {content === undefined ? (
        children
      ) : (
        <div className="overflow-hidden rounded-lg border border-line">
          <CodeLines code={content} language={source.language} startLine={source.start_line} />
        </div>
      )}
    </div>
  );
}
