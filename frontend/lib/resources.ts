"use client";

import { useEffect, useState } from "react";
import { apiJson } from "./api";
import type { ChunksPage, CodeChunk, SourceCitation } from "./types";

const cache = new Map<string, Promise<unknown>>();

function cached<T>(key: string, load: () => Promise<T>): Promise<T> {
  let request = cache.get(key) as Promise<T> | undefined;
  if (!request) {
    request = load();
    cache.set(key, request);
    // Failed requests are forgotten so they can be retried.
    request.catch(() => cache.delete(key));
  }
  return request;
}

export interface ResourceRequest {
  /** Changes whenever the underlying data may have changed. */
  key: string;
  path: string;
}

export interface Resources<T> {
  data: Record<string, T>;
  failed: Record<string, true>;
  loading: boolean;
}

/** Load several GET endpoints, reusing responses across pages. */
export function useResources<T>(requests: ResourceRequest[]): Resources<T> {
  const [data, setData] = useState<Record<string, T>>({});
  const [failed, setFailed] = useState<Record<string, true>>({});
  const signature = JSON.stringify(requests);

  useEffect(() => {
    let active = true;
    for (const { key, path } of JSON.parse(signature) as ResourceRequest[]) {
      cached(key, () => apiJson<T>(path)).then(
        (value) => {
          if (active) setData((previous) => (previous[key] === value ? previous : { ...previous, [key]: value }));
        },
        () => {
          if (active) setFailed((previous) => ({ ...previous, [key]: true }));
        },
      );
    }
    return () => {
      active = false;
    };
  }, [signature]);

  const loading = requests.some(({ key }) => !(key in data) && !(key in failed));
  return { data, failed, loading };
}

const CHUNK_PAGE_SIZE = 500;

/** There is no single-chunk endpoint, so page through the repository's chunks until found. */
async function findChunk(repositoryId: number, source: SourceCitation): Promise<CodeChunk | null> {
  const language = source.language ? `&language=${encodeURIComponent(source.language)}` : "";
  for (let offset = 0; ; offset += CHUNK_PAGE_SIZE) {
    const page = await apiJson<ChunksPage>(
      `/api/repositories/${repositoryId}/chunks?limit=${CHUNK_PAGE_SIZE}&offset=${offset}${language}`,
    );
    const match = page.chunks.find((chunk) => chunk.id === source.chunk_id);
    if (match) return match.file_path === source.file_path ? match : null;
    if (page.chunks.length === 0 || offset + page.chunks.length >= page.total) return null;
  }
}

export type ChunkState =
  | { status: "loading" }
  | { status: "ready"; chunk: CodeChunk }
  | { status: "missing" }
  | { status: "error"; message: string };

export function useCitedChunk(repositoryId: number, source: SourceCitation): ChunkState {
  const key = `chunk:${repositoryId}:${source.chunk_id}:${source.file_path}`;
  const [result, setResult] = useState<{ key: string; state: ChunkState } | null>(null);

  useEffect(() => {
    let active = true;
    cached(key, () => findChunk(repositoryId, source)).then(
      (chunk) => {
        if (active) setResult({ key, state: chunk ? { status: "ready", chunk } : { status: "missing" } });
      },
      (error: unknown) => {
        const message = error instanceof Error ? error.message : "Could not load the cited code.";
        if (active) setResult({ key, state: { status: "error", message } });
      },
    );
    return () => {
      active = false;
    };
    // `key` identifies both inputs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return result?.key === key ? result.state : { status: "loading" };
}
