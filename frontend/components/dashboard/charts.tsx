"use client";

import { useState } from "react";
import { ChartBarIcon, Table2Icon } from "@/components/icons";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Section } from "@/components/ui/layout";
import { formatNumber, formatPercent, languageName } from "@/lib/format";
import { activeEmbeddings, fullName } from "@/lib/repositories";
import { useResources } from "@/lib/resources";
import type { Repository, RepositoryFile } from "@/lib/types";
import { useWorkspace } from "@/providers/workspace-provider";

const METRICS = [
  { label: "Discovered files", color: "bg-chart-files", value: (repository: Repository) => repository.file_count },
  { label: "Chunks", color: "bg-chart-chunks", value: (repository: Repository) => repository.chunk_count },
  { label: "Embeddings", color: "bg-chart-embeddings", value: activeEmbeddings },
];

const CHART_LIMIT = 6;
const LANGUAGE_LIMIT = 8;

/** A single horizontal bar with its value at the tip. */
function Bar({ share, color, label }: { share: number; color: string; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <div className="min-w-0 flex-1 border-l border-line-strong">
        <div
          className={`h-2.5 rounded-r ${color}`}
          // Non-zero values stay visible even when tiny next to the maximum.
          style={{ width: share > 0 ? `max(2px, ${share * 100}%)` : 0 }}
        />
      </div>
      <span className="w-16 shrink-0 text-right text-xs tabular-nums text-ink-soft">{label}</span>
    </div>
  );
}

export function RepositoryMetricsChart({ repositories }: { repositories: Repository[] }) {
  const [asTable, setAsTable] = useState(false);
  const ranked = [...repositories].sort((a, b) => b.chunk_count - a.chunk_count || b.file_count - a.file_count);
  const charted = ranked.slice(0, CHART_LIMIT);
  const maximum = Math.max(1, ...charted.flatMap((repository) => METRICS.map((metric) => metric.value(repository))));
  const ToggleIcon = asTable ? ChartBarIcon : Table2Icon;

  return (
    <Section
      title="Files, chunks and embeddings"
      description={
        !asTable && ranked.length > CHART_LIMIT
          ? `Top ${CHART_LIMIT} of ${ranked.length} repositories by chunk count. The table lists all.`
          : "Discovered files, code chunks and active-model embeddings, on one shared scale."
      }
      actions={
        <button
          type="button"
          onClick={() => setAsTable((value) => !value)}
          className="inline-flex h-8 items-center gap-1.5 rounded-md border border-line px-2.5 text-xs font-medium text-ink-soft hover:bg-canvas"
        >
          <ToggleIcon className="size-3.5" />
          {asTable ? "Show chart" : "Show table"}
        </button>
      }
    >
      {asTable ? (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-muted">
              <tr className="border-b border-line">
                <th className="py-2 pr-3 font-medium">Repository</th>
                {METRICS.map((metric) => (
                  <th key={metric.label} className="py-2 pl-3 text-right font-medium">
                    {metric.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ranked.map((repository) => (
                <tr key={repository.id} className="border-b border-line last:border-0">
                  <th scope="row" className="py-2 pr-3 font-normal text-ink">
                    {fullName(repository)}
                  </th>
                  {METRICS.map((metric) => (
                    <td key={metric.label} className="py-2 pl-3 text-right tabular-nums text-ink-soft">
                      {formatNumber(metric.value(repository))}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <ul aria-label="Legend" className="mb-4 flex flex-wrap gap-4">
            {METRICS.map((metric) => (
              <li key={metric.label} className="flex items-center gap-1.5 text-xs text-ink-soft">
                <span aria-hidden="true" className={`size-2.5 rounded-sm ${metric.color}`} />
                {metric.label}
              </li>
            ))}
          </ul>
          <ul className="space-y-4">
            {charted.map((repository) => (
              <li key={repository.id} className="-mx-2 rounded-lg px-2 py-1 hover:bg-canvas">
                <p className="mb-1 truncate text-[13px] font-medium text-ink">{fullName(repository)}</p>
                <ul className="space-y-0.5">
                  {METRICS.map((metric) => {
                    const value = metric.value(repository);
                    return (
                      <li key={metric.label} title={`${fullName(repository)} · ${metric.label}: ${formatNumber(value)}`}>
                        <span className="sr-only">{metric.label}: </span>
                        <Bar share={value / maximum} color={metric.color} label={formatNumber(value)} />
                      </li>
                    );
                  })}
                </ul>
              </li>
            ))}
          </ul>
        </>
      )}
    </Section>
  );
}

export function LanguageChart({ repositories }: { repositories: Repository[] }) {
  const { importVersion } = useWorkspace();
  const requests = repositories
    .filter((repository) => repository.file_count > 0)
    .map((repository) => ({
      key: `files:${repository.id}:${repository.file_count}:${repository.updated_at}:${importVersion}`,
      path: `/api/repositories/${repository.id}/files`,
    }));
  const { data, failed, loading } = useResources<RepositoryFile[]>(requests);

  const counts = new Map<string, number>();
  for (const { key } of requests) {
    for (const file of data[key] ?? []) {
      const language = file.language ?? "unknown";
      counts.set(language, (counts.get(language) ?? 0) + 1);
    }
  }
  const sorted = [...counts].sort((a, b) => b[1] - a[1]);
  const total = sorted.reduce((sum, [, count]) => sum + count, 0);
  const top = sorted.slice(0, LANGUAGE_LIMIT).map(([language, count]) => ({ name: languageName(language), count }));
  const rest = sorted.slice(LANGUAGE_LIMIT).reduce((sum, [, count]) => sum + count, 0);
  if (rest > 0) top.push({ name: "Other", count: rest });
  const maximum = Math.max(1, ...top.map((entry) => entry.count));
  const failures = requests.filter(({ key }) => failed[key]).length;

  return (
    <Section title="Language distribution" description="Share of discovered files, across all repositories.">
      {loading ? (
        <div className="space-y-3" role="status" aria-label="Loading language data">
          {[100, 70, 50, 35].map((width) => (
            <div key={width} style={{ width: `${width}%` }}>
              <Skeleton className="h-7" />
            </div>
          ))}
        </div>
      ) : (
        <>
          {failures > 0 && (
            <Alert tone="warning" title="Partial data" className="mb-4">
              File lists could not be loaded for {failures} of {requests.length} repositories.
            </Alert>
          )}
          {total === 0 ? (
            <p className="text-sm text-muted">No file data available.</p>
          ) : (
            <ul className="space-y-3">
              {top.map((entry) => (
                <li
                  key={entry.name}
                  title={`${entry.name}: ${formatNumber(entry.count)} of ${formatNumber(total)} files`}
                >
                  <div className="mb-1 flex items-baseline justify-between gap-2 text-xs">
                    <span className="truncate font-medium text-ink">{entry.name}</span>
                    <span className="shrink-0 tabular-nums text-muted">
                      {formatNumber(entry.count)} {entry.count === 1 ? "file" : "files"}
                    </span>
                  </div>
                  <Bar share={entry.count / maximum} color="bg-primary" label={formatPercent(entry.count / total)} />
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </Section>
  );
}
