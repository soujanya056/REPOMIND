"use client";

import Link from "next/link";
import {
  ArrowRightIcon,
  BlocksIcon,
  DownloadIcon,
  FilesIcon,
  FolderGit2Icon,
  FolderPlusIcon,
  SearchIcon,
  SparklesIcon,
  TriangleAlertIcon,
  WaypointsIcon,
  type Icon,
} from "@/components/icons";
import { StageBadge } from "@/components/repositories/stage-badge";
import { useEmbeddedAt } from "@/components/repositories/use-embedded-at";
import { BackendStatus } from "@/components/shell/backend-status";
import { Button, buttonClasses } from "@/components/ui/button";
import { EmptyState, Skeleton } from "@/components/ui/feedback";
import { Card, PageContainer, PageHeader, Section } from "@/components/ui/layout";
import { formatDateTime, formatNumber } from "@/lib/format";
import { dashboardTotals, fullName, indexStage } from "@/lib/repositories";
import type { Repository } from "@/lib/types";
import { useWorkspace } from "@/providers/workspace-provider";
import { LanguageChart, RepositoryMetricsChart } from "./charts";

const QUICK_ACTIONS: { href: string; title: string; description: string; icon: Icon }[] = [
  { href: "/repositories#import", title: "Import a repository", description: "Clone a public repo and list its files", icon: DownloadIcon },
  { href: "/search", title: "Semantic Search", description: "Find code by describing what it does", icon: SearchIcon },
  { href: "/assistant", title: "Ask AI", description: "Get answers with source citations", icon: SparklesIcon },
];

function QuickActions() {
  return (
    <nav aria-label="Quick actions" className="grid grid-cols-1 gap-3 md:grid-cols-3">
      {QUICK_ACTIONS.map(({ href, title, description, icon: IconComponent }) => (
        <Link
          key={href}
          href={href}
          className="group flex items-center gap-3 rounded-xl border border-line bg-surface p-4 shadow-card transition-colors hover:border-primary-line hover:bg-primary-soft/40"
        >
          <span className="flex size-10 items-center justify-center rounded-lg border border-primary-line bg-primary-soft text-primary">
            <IconComponent className="size-[18px]" />
          </span>
          <span className="min-w-0 flex-1">
            <span className="block text-sm font-semibold text-ink">{title}</span>
            <span className="block truncate text-[13px] text-muted">{description}</span>
          </span>
          <ArrowRightIcon className="size-4 text-muted transition-transform group-hover:translate-x-0.5 group-hover:text-primary" />
        </Link>
      ))}
    </nav>
  );
}

function Statistics({ repositories, status }: { repositories: Repository[]; status: "loading" | "ready" | "error" }) {
  const totals = dashboardTotals(repositories);
  const { supportedFiles, parsedFiles, indexedFiles, activeEmbeddings, otherModelEmbeddings } = totals;
  const breakdown =
    supportedFiles === null || parsedFiles === null || indexedFiles === null
      ? "Breakdown not reported by the backend"
      : `${formatNumber(supportedFiles)} supported · ${formatNumber(parsedFiles)} parsed · ${formatNumber(indexedFiles)} indexed`;
  const modelNote =
    activeEmbeddings === null
      ? "Not reported by the backend"
      : otherModelEmbeddings
        ? `Active model · ${formatNumber(otherModelEmbeddings)} more from other models`
        : "Active model";
  const statistics: { label: string; value: number | null; note?: string; icon: Icon; color: string }[] = [
    { label: "Total repositories", value: totals.repositories, icon: FolderGit2Icon, color: "text-primary" },
    { label: "Discovered files", value: totals.discoveredFiles, note: breakdown, icon: FilesIcon, color: "text-chart-files" },
    { label: "Code chunks", value: totals.chunks, icon: BlocksIcon, color: "text-chart-chunks" },
    { label: "Embeddings generated", value: activeEmbeddings, note: modelNote, icon: WaypointsIcon, color: "text-chart-embeddings" },
  ];

  return (
    <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      {statistics.map(({ label, value, note, icon: IconComponent, color }) => (
        <Card key={label} className="p-4 sm:p-5">
          <dt className="flex items-start justify-between gap-2 text-[13px] text-muted">
            {label}
            <IconComponent className={`size-4 ${color}`} />
          </dt>
          <dd className="mt-2 text-2xl font-semibold tracking-tight text-ink">
            {status === "loading" ? (
              <Skeleton className="h-8 w-16" />
            ) : status === "error" || value === null ? (
              <span title="Not available">—</span>
            ) : (
              formatNumber(value)
            )}
          </dd>
          {note && status === "ready" && <dd className="mt-1 text-xs text-muted">{note}</dd>}
        </Card>
      ))}
    </dl>
  );
}

const STAGE_GROUPS = [
  { label: "Ready", color: "bg-primary", stages: ["ready"] },
  { label: "Partially embedded", color: "bg-warn", stages: ["partial"] },
  { label: "Needs embeddings", color: "bg-accent", stages: ["parsed"] },
  { label: "Needs parsing", color: "bg-line-strong", stages: ["imported"] },
  { label: "No supported files", color: "bg-muted", stages: ["unsupported"] },
  { label: "No files", color: "bg-line", stages: ["empty"] },
];

function IndexingStatus({ repositories }: { repositories: Repository[] }) {
  const groups = STAGE_GROUPS.map((group) => ({
    ...group,
    count: repositories.filter((repository) => group.stages.includes(indexStage(repository))).length,
  })).filter((group) => group.count > 0);

  return (
    <Section
      title="Indexing status"
      description="How far each repository is through import, parsing and embedding."
      actions={
        <Link href="/repositories" className="rounded text-[13px] font-medium text-primary hover:underline">
          Manage
        </Link>
      }
    >
      <div aria-hidden="true" className="flex h-2.5 gap-0.5 overflow-hidden rounded-full">
        {groups.map((group) => (
          <div key={group.label} className={group.color} style={{ flexGrow: group.count }} />
        ))}
      </div>
      <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1">
        {groups.map((group) => (
          <li key={group.label} className="flex items-center gap-1.5 text-xs text-ink-soft">
            <span aria-hidden="true" className={`size-2.5 rounded-sm ${group.color}`} />
            {group.label} <span className="font-semibold tabular-nums">{group.count}</span>
          </li>
        ))}
      </ul>
      <ul className="mt-4 max-h-80 divide-y divide-line overflow-y-auto border-t border-line">
        {repositories.map((repository) => (
          <li key={repository.id} className="flex flex-wrap items-center justify-between gap-2 py-2.5">
            <span className="min-w-0 truncate text-sm text-ink">{fullName(repository)}</span>
            <StageBadge repository={repository} />
          </li>
        ))}
      </ul>
    </Section>
  );
}

function RecentActivity({ repositories }: { repositories: Repository[] }) {
  const embeddedAt = useEmbeddedAt(repositories);
  const events = repositories
    .flatMap((repository) => {
      const name = fullName(repository);
      const items = [
        { key: `import-${repository.id}`, at: repository.created_at, label: "Repository imported", name, icon: DownloadIcon },
      ];
      if (repository.updated_at !== repository.created_at) {
        items.push({ key: `update-${repository.id}`, at: repository.updated_at, label: "Repository updated", name, icon: FolderPlusIcon });
      }
      if (embeddedAt[repository.id]) {
        items.push({ key: `embed-${repository.id}`, at: embeddedAt[repository.id], label: "Embeddings generated", name, icon: WaypointsIcon });
      }
      return items;
    })
    .sort((a, b) => Date.parse(b.at) - Date.parse(a.at))
    .slice(0, 7);

  return (
    <Section title="Recent activity" description="Latest recorded events for your repositories.">
      <ol className="space-y-4">
        {events.map(({ key, at, label, name, icon: IconComponent }) => (
          <li key={key} className="flex gap-3">
            <span className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-line bg-canvas text-muted">
              <IconComponent />
            </span>
            <div className="min-w-0">
              <p className="truncate text-sm text-ink">
                {label} · <span className="font-medium">{name}</span>
              </p>
              <time dateTime={at} className="text-xs text-muted">
                {formatDateTime(at)}
              </time>
            </div>
          </li>
        ))}
      </ol>
    </Section>
  );
}

export function DashboardView() {
  const { repositories, repositoriesStatus, repositoriesError, checkBackend } = useWorkspace();

  return (
    <PageContainer>
      <PageHeader
        title="Welcome to RepoMind"
        description="Understand GitHub codebases with semantic search and answers grounded in the source."
        actions={<BackendStatus />}
      />
      <QuickActions />
      <section aria-label="Repository overview">
        <Statistics repositories={repositories} status={repositoriesStatus} />
      </section>

      {repositoriesStatus === "loading" ? (
        <div className="grid gap-6 lg:grid-cols-3" role="status" aria-label="Loading dashboard">
          <Skeleton className="h-72 rounded-xl lg:col-span-2" />
          <Skeleton className="h-72 rounded-xl" />
        </div>
      ) : repositoriesStatus === "error" ? (
        <EmptyState
          icon={TriangleAlertIcon}
          title="Repository data is unavailable"
          action={
            <Button variant="secondary" size="sm" onClick={() => void checkBackend()}>
              Try again
            </Button>
          }
        >
          {repositoriesError}
        </EmptyState>
      ) : repositories.length === 0 ? (
        <EmptyState
          icon={FolderGit2Icon}
          title="No repositories yet"
          action={
            <Link href="/repositories#import" className={buttonClasses("primary", "md")}>
              <DownloadIcon />
              Import your first repository
            </Link>
          }
        >
          Charts and activity appear here once a repository has been imported.
        </EmptyState>
      ) : (
        <>
          <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-5">
            <div className="min-w-0 lg:col-span-3">
              <RepositoryMetricsChart repositories={repositories} />
            </div>
            <div className="min-w-0 lg:col-span-2">
              <LanguageChart repositories={repositories} />
            </div>
          </div>
          <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-5">
            <div className="min-w-0 lg:col-span-3">
              <IndexingStatus repositories={repositories} />
            </div>
            <div className="min-w-0 lg:col-span-2">
              <RecentActivity repositories={repositories} />
            </div>
          </div>
        </>
      )}
    </PageContainer>
  );
}
