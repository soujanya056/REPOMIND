"use client";

import { CodeDetails } from "@/components/code/code-details";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { useCitedChunk } from "@/lib/resources";
import type { Repository, SourceCitation } from "@/lib/types";

export function SourceDetails({
  repositoryId,
  repository,
  source,
}: {
  repositoryId: number;
  repository?: Repository;
  source: SourceCitation;
}) {
  const state = useCitedChunk(repositoryId, source);

  return (
    <CodeDetails
      source={source}
      repository={repository}
      content={state.status === "ready" ? state.chunk.content : undefined}
    >
      {state.status === "loading" ? (
        <div className="space-y-2" role="status" aria-label="Loading cited code">
          <Skeleton className="h-4 w-3/4" />
          <Skeleton className="h-4 w-1/2" />
          <Skeleton className="h-4 w-2/3" />
        </div>
      ) : state.status === "missing" ? (
        <Alert title="This chunk is no longer in the index">
          The repository was probably parsed or imported again after this answer. The file may still be available on
          GitHub.
        </Alert>
      ) : state.status === "error" ? (
        <Alert tone="error" title="The cited code could not be loaded">
          {state.message}
        </Alert>
      ) : null}
    </CodeDetails>
  );
}
