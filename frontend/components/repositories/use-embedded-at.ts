"use client";

import { useResources } from "@/lib/resources";
import type { EmbeddingsPage, Repository } from "@/lib/types";
import { useWorkspace } from "@/providers/workspace-provider";

/**
 * When each repository was last embedded. The list endpoint has no such field, so
 * this reads one embedding record; a run replaces them all in a single transaction.
 */
export function useEmbeddedAt(repositories: Repository[]): Record<number, string> {
  const { operations, importVersion } = useWorkspace();
  const requests = repositories
    .filter((repository) => (repository.embedding_count ?? 0) > 0)
    .map((repository) => ({
      id: repository.id,
      key: `embedded:${repository.id}:${repository.embedding_count}:${operations[repository.id]?.version ?? 0}:${importVersion}`,
      path: `/api/repositories/${repository.id}/embeddings?limit=1`,
    }));
  const { data } = useResources<EmbeddingsPage>(requests.map(({ key, path }) => ({ key, path })));

  const result: Record<number, string> = {};
  for (const { id, key } of requests) {
    const createdAt = data[key]?.embeddings[0]?.created_at;
    if (createdAt) result[id] = createdAt;
  }
  return result;
}
