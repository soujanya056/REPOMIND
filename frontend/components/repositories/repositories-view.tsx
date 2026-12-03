"use client";

import { useState } from "react";
import { FolderGit2Icon, RefreshCwIcon, SearchIcon, TriangleAlertIcon } from "@/components/icons";
import { Button } from "@/components/ui/button";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Input } from "@/components/ui/form";
import { PageContainer, PageHeader } from "@/components/ui/layout";
import { fullName } from "@/lib/repositories";
import { useWorkspace } from "@/providers/workspace-provider";
import { ImportPanel } from "./import-panel";
import { RepositoryCard } from "./repository-card";
import { useEmbeddedAt } from "./use-embedded-at";

export function RepositoriesView() {
  const { repositories, repositoriesStatus, repositoriesError, refreshRepositories } = useWorkspace();
  const [refreshing, setRefreshing] = useState(false);
  const [filter, setFilter] = useState("");
  const embeddedAt = useEmbeddedAt(repositories);
  const needle = filter.trim().toLowerCase();
  const visible = needle
    ? repositories.filter((repository) => fullName(repository).toLowerCase().includes(needle))
    : repositories;

  const refresh = async () => {
    setRefreshing(true);
    await refreshRepositories();
    setRefreshing(false);
  };

  return (
    <PageContainer>
      <PageHeader
        title="Repositories"
        description="Import a repository, parse it into code chunks, then generate embeddings to make it searchable."
        actions={
          <Button variant="secondary" size="sm" icon={RefreshCwIcon} loading={refreshing} onClick={() => void refresh()}>
            Refresh
          </Button>
        }
      />

      <ImportPanel />

      <section aria-label="Imported repositories" className="space-y-3">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <h2 className="text-sm font-semibold text-ink">
            Imported repositories
            {repositoriesStatus === "ready" && <span className="ml-2 font-normal text-muted">{repositories.length}</span>}
          </h2>
          {repositories.length > 4 && (
            <Input
              className="sm:w-72"
              icon={SearchIcon}
              type="search"
              aria-label="Filter repositories by name"
              placeholder="Filter by name"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
            />
          )}
        </div>

        {repositoriesError && repositoriesStatus === "ready" && (
          <Alert tone="warning" title="The list could not be refreshed">
            {repositoriesError} Showing the last loaded data.
          </Alert>
        )}

        {repositoriesStatus === "loading" ? (
          <div className="space-y-3" role="status" aria-label="Loading repositories">
            <Skeleton className="h-36 w-full rounded-xl" />
            <Skeleton className="h-36 w-full rounded-xl" />
          </div>
        ) : repositoriesStatus === "error" ? (
          <EmptyState
            icon={TriangleAlertIcon}
            title="Repositories could not be loaded"
            action={
              <Button variant="secondary" size="sm" icon={RefreshCwIcon} onClick={() => void refresh()}>
                Try again
              </Button>
            }
          >
            {repositoriesError}
          </EmptyState>
        ) : repositories.length === 0 ? (
          <EmptyState icon={FolderGit2Icon} title="No repositories yet">
            Paste a public GitHub URL above, or pick one of the samples, to import your first repository.
          </EmptyState>
        ) : visible.length === 0 ? (
          <EmptyState icon={SearchIcon} title="No repositories match that name" />
        ) : (
          visible.map((repository) => (
            <RepositoryCard key={repository.id} repository={repository} embeddedAt={embeddedAt[repository.id] ?? null} />
          ))
        )}
      </section>
    </PageContainer>
  );
}
