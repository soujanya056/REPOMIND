"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { CodeDetails } from "@/components/code/code-details";
import { FolderGit2Icon, SearchIcon, SlidersHorizontalIcon, WaypointsIcon } from "@/components/icons";
import { Button, buttonClasses } from "@/components/ui/button";
import { Drawer } from "@/components/ui/drawer";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { LabelledSelect } from "@/components/ui/form";
import { Card, PageContainer, PageHeader } from "@/components/ui/layout";
import { formatPercent, languageName } from "@/lib/format";
import { SEARCH_TOP_K_OPTIONS } from "@/lib/preferences";
import { fileExtension, fullName, isParseable, isSearchable, setupNotice } from "@/lib/repositories";
import type { SearchResult } from "@/lib/types";
import { useSearch } from "@/providers/search-provider";
import { useWorkspace } from "@/providers/workspace-provider";
import { ResultCard } from "./result-card";

const SUGGESTIONS = [
  "Where is the application entry point?",
  "Function that connects to the database",
  "How are API errors handled?",
  "Input validation logic",
  "Code that reads configuration or environment variables",
];

const unique = (values: string[]) => [...new Set(values)].sort();

export function SearchView() {
  const { repositories, repositoriesStatus } = useWorkspace();
  const search = useSearch();
  const { focusRequest, consumeFocusRequest } = search;
  const input = useRef<HTMLInputElement>(null);
  const [inspected, setInspected] = useState<SearchResult | null>(null);
  const repository = repositories.find((item) => item.id === search.repositoryId);
  const searchable = repository ? isSearchable(repository) : false;
  const notice = repository ? setupNotice(repository) : null;
  const loading = search.status === "loading";
  const results = search.response?.results ?? [];
  const languages = unique(results.map((result) => result.language ?? "unknown"));
  const types = unique(results.map((result) => fileExtension(result.file_path)));
  const visible = results.filter(
    (result) =>
      (!search.languageFilter || (result.language ?? "unknown") === search.languageFilter) &&
      (!search.typeFilter || fileExtension(result.file_path) === search.typeFilter),
  );

  useEffect(() => {
    if (consumeFocusRequest()) input.current?.focus();
  }, [focusRequest, consumeFocusRequest]);

  return (
    <PageContainer className="!max-w-5xl">
      <PageHeader
        title="Semantic Search"
        description={
          repository ? (
            <>
              Describe what the code does. Searching in{" "}
              <span className="font-medium text-ink">{fullName(repository)}</span>.
            </>
          ) : (
            "Describe what the code does to find it by meaning rather than exact words."
          )
        }
      />

      {repositoriesStatus === "ready" && repositories.length === 0 && (
        <EmptyState
          icon={FolderGit2Icon}
          title="Import a repository to start searching"
          action={
            <Link href="/repositories#import" className={buttonClasses()}>
              Import a repository
            </Link>
          }
        />
      )}

      {notice && (
        <Alert
          tone={repository && isParseable(repository) ? "warning" : "info"}
          title={notice.title}
          action={
            <Link href="/repositories" className={buttonClasses("secondary", "sm")}>
              Open Repositories
            </Link>
          }
        >
          {notice.detail}
        </Alert>
      )}

      <Card className="p-4 sm:p-5">
        <form
          role="search"
          className="flex flex-col gap-3 sm:flex-row"
          onSubmit={(event) => {
            event.preventDefault();
            void search.runSearch();
          }}
        >
          <div className="relative flex-1">
            <SearchIcon className="pointer-events-none absolute left-4 top-1/2 size-5 -translate-y-1/2 text-muted" />
            <input
              ref={input}
              type="search"
              required
              aria-label="Search query"
              placeholder="e.g. function that validates an API key"
              value={search.query}
              onChange={(event) => search.setQuery(event.target.value)}
              className="h-12 w-full rounded-lg border border-line-strong bg-surface pl-12 pr-4 text-base text-ink shadow-card placeholder:text-muted focus:border-primary"
            />
          </div>
          <Button type="submit" size="lg" loading={loading} disabled={!search.repositoryId || !search.query.trim() || (repository !== undefined && !isParseable(repository))}>
            {loading ? "Searching…" : "Search code"}
          </Button>
        </form>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-xs text-muted">Suggestions:</span>
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => {
                search.setQuery(suggestion);
                input.current?.focus();
              }}
              className="rounded-md border border-line px-2.5 py-1 text-xs text-ink-soft hover:border-primary-line hover:bg-primary-soft hover:text-primary-hover"
            >
              {suggestion}
            </button>
          ))}
        </div>

        <div className="mt-4 flex flex-col gap-3 border-t border-line pt-4 md:flex-row md:flex-wrap md:items-center">
          <LabelledSelect label="Results" value={search.topK} onChange={(event) => search.setTopK(Number(event.target.value))}>
            {SEARCH_TOP_K_OPTIONS.map((option) => (
              <option key={option} value={option}>
                Top {option}
              </option>
            ))}
          </LabelledSelect>
          <LabelledSelect
            label="Language"
            disabled={results.length === 0}
            value={search.languageFilter}
            onChange={(event) => search.setLanguageFilter(event.target.value)}
          >
            <option value="">All languages</option>
            {languages.map((language) => (
              <option key={language} value={language}>
                {languageName(language)}
              </option>
            ))}
          </LabelledSelect>
          <LabelledSelect
            label="File type"
            disabled={results.length === 0}
            value={search.typeFilter}
            onChange={(event) => search.setTypeFilter(event.target.value)}
          >
            <option value="">All file types</option>
            {types.map((type) => (
              <option key={type} value={type}>
                {type}
              </option>
            ))}
          </LabelledSelect>
          <p className="flex items-center gap-1.5 text-xs text-muted md:ml-auto">
            <SlidersHorizontalIcon className="size-3.5" />
            Language and file type narrow the returned results.
          </p>
        </div>
      </Card>

      <div aria-live="polite" className="sr-only">
        {loading
          ? "Searching"
          : search.status === "success"
            ? `${visible.length} results shown`
            : ""}
      </div>

      {loading ? (
        <div className="space-y-3" aria-label="Loading results">
          <p className="text-[13px] text-muted">Encoding the query and ranking code chunks…</p>
          {[0, 1, 2].map((item) => (
            <Card key={item} className="space-y-3 p-4">
              <Skeleton className="h-4 w-48" />
              <Skeleton className="h-3 w-72 max-w-full" />
              <Skeleton className="h-28 w-full" />
            </Card>
          ))}
        </div>
      ) : search.status === "error" ? (
        <Alert
          tone="error"
          title="Search failed"
          action={
            <Button variant="secondary" size="sm" onClick={() => void search.runSearch()}>
              Try again
            </Button>
          }
        >
          {search.error}
        </Alert>
      ) : search.response && results.length === 0 ? (
        <EmptyState icon={SearchIcon} title="No matching code found">
          {search.response.message ||
            `No code chunks reached the similarity threshold of ${formatPercent(search.response.threshold, 0)}. Try describing the behaviour in more detail.`}
        </EmptyState>
      ) : search.response ? (
        <section aria-label="Search results" className="space-y-3">
          <div className="flex flex-col gap-1 text-[13px] text-muted sm:flex-row sm:justify-between">
            <p>
              <span className="font-semibold text-ink">
                {visible.length === results.length ? results.length : `${visible.length} of ${results.length}`}
              </span>{" "}
              {results.length === 1 ? "result" : "results"} for “{search.response.query}”
            </p>
            <p className="font-mono text-xs">
              {search.response.model_name} · threshold {formatPercent(search.response.threshold, 0)}
            </p>
          </div>
          {visible.length === 0 ? (
            <EmptyState
              icon={SlidersHorizontalIcon}
              title="No results match these filters"
              action={
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    search.setLanguageFilter("");
                    search.setTypeFilter("");
                  }}
                >
                  Clear filters
                </Button>
              }
            />
          ) : (
            visible.map((result) => (
              <ResultCard
                key={result.chunk_id}
                result={result}
                rank={results.indexOf(result) + 1}
                onInspect={() => setInspected(result)}
              />
            ))
          )}
        </section>
      ) : searchable ? (
        <EmptyState icon={WaypointsIcon} title="Search this codebase by meaning">
          Enter a description or pick a suggestion. Results are ranked by how similar each code chunk is to your query.
        </EmptyState>
      ) : null}

      {inspected && (
        <Drawer title="Code result" onClose={() => setInspected(null)}>
          <CodeDetails source={inspected} content={inspected.content} repository={repository} />
        </Drawer>
      )}
    </PageContainer>
  );
}
