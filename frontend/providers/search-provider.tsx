"use client";

import { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";
import { apiJson, errorMessage, postJson } from "@/lib/api";
import { usePreferences } from "@/lib/preferences";
import { resolveRepositoryId } from "@/lib/repositories";
import type { SearchResponse } from "@/lib/types";
import { useWorkspace } from "./workspace-provider";

type SearchStatus = "idle" | "loading" | "success" | "error";

interface SearchState {
  status: SearchStatus;
  response: SearchResponse | null;
  error: string | null;
}

const IDLE: SearchState = { status: "idle", response: null, error: null };

interface Search extends SearchState {
  repositoryId: number | null;
  selectRepository: (id: number) => void;
  query: string;
  setQuery: (query: string) => void;
  topK: number;
  setTopK: (topK: number) => void;
  /** Client-side refinements of the returned results. Empty string means "all". */
  languageFilter: string;
  setLanguageFilter: (value: string) => void;
  typeFilter: string;
  setTypeFilter: (value: string) => void;
  runSearch: (query?: string) => Promise<void>;
  /** Set by the keyboard shortcut; the search page consumes it to focus the input. */
  focusRequest: number;
  requestFocus: () => void;
  consumeFocusRequest: () => boolean;
}

const SearchContext = createContext<Search | null>(null);

export function useSearch(): Search {
  const context = useContext(SearchContext);
  if (!context) throw new Error("useSearch must be used inside SearchProvider");
  return context;
}

export function SearchProvider({ children }: { children: React.ReactNode }) {
  const { repositories } = useWorkspace();
  const preferences = usePreferences();
  const [chosenId, setChosenId] = useState<number | null>(null);
  const [query, setQuery] = useState("");
  const [topKChoice, setTopK] = useState<number | null>(null);
  const [state, setState] = useState<SearchState>(IDLE);
  const [languageFilter, setLanguageFilter] = useState("");
  const [typeFilter, setTypeFilter] = useState("");
  const [focusRequest, setFocusRequest] = useState(0);
  const pendingFocus = useRef(false);
  const controller = useRef<AbortController | null>(null);

  const repositoryId = resolveRepositoryId(repositories, chosenId);
  const topK = topKChoice ?? preferences.searchTopK;

  const selectRepository = useCallback(
    (id: number) => {
      setChosenId(id);
      if (id === repositoryId) return;
      controller.current?.abort();
      controller.current = null;
      setState(IDLE);
      setLanguageFilter("");
      setTypeFilter("");
    },
    [repositoryId],
  );

  const runSearch = useCallback(
    async (override?: string) => {
      const text = (override ?? query).trim();
      if (!text || repositoryId === null) return;

      controller.current?.abort();
      const request = new AbortController();
      controller.current = request;
      setChosenId(repositoryId);
      setLanguageFilter("");
      setTypeFilter("");
      setState({ status: "loading", response: null, error: null });

      try {
        const response = await apiJson<SearchResponse>(
          `/api/repositories/${repositoryId}/search`,
          postJson({ query: text, top_k: topK }, request.signal),
        );
        if (controller.current === request) setState({ status: "success", response, error: null });
      } catch (error) {
        if (controller.current === request) {
          setState({ status: "error", response: null, error: errorMessage(error, "Search failed.") });
        }
      }
    },
    [query, repositoryId, topK],
  );

  const requestFocus = useCallback(() => {
    pendingFocus.current = true;
    setFocusRequest((value) => value + 1);
  }, []);

  const consumeFocusRequest = useCallback(() => {
    const pending = pendingFocus.current;
    pendingFocus.current = false;
    return pending;
  }, []);

  const value = useMemo<Search>(
    () => ({
      ...state,
      repositoryId,
      selectRepository,
      query,
      setQuery,
      topK,
      setTopK,
      languageFilter,
      setLanguageFilter,
      typeFilter,
      setTypeFilter,
      runSearch,
      focusRequest,
      requestFocus,
      consumeFocusRequest,
    }),
    [
      state,
      repositoryId,
      selectRepository,
      query,
      topK,
      languageFilter,
      typeFilter,
      runSearch,
      focusRequest,
      requestFocus,
      consumeFocusRequest,
    ],
  );

  return <SearchContext.Provider value={value}>{children}</SearchContext.Provider>;
}
