"use client";

import { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";
import { apiFetch, errorMessage, postJson } from "@/lib/api";
import { usePreferences } from "@/lib/preferences";
import { resolveRepositoryId } from "@/lib/repositories";
import { readChatStream } from "@/lib/sse";
import type { AnswerMetrics, ChatStreamEvent, SourceCitation } from "@/lib/types";
import { useWorkspace } from "./workspace-provider";

/** The same history window the backend was already being sent. */
const HISTORY_MESSAGES = 4;

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  status: "streaming" | "done" | "stopped" | "error";
  error?: string;
  sources?: SourceCitation[];
  metrics?: AnswerMetrics;
  modelProvider?: string;
  modelName?: string;
}

interface Chat {
  repositoryId: number | null;
  selectRepository: (id: number) => void;
  /** The conversation for the selected repository. */
  messages: ChatMessage[];
  /** Repository whose answer is currently streaming, if any. */
  streamingRepositoryId: number | null;
  provider: string | null;
  setProvider: (provider: string) => void;
  topK: number;
  setTopK: (topK: number) => void;
  send: (question: string) => void;
  stop: () => void;
  clear: () => void;
}

const ChatContext = createContext<Chat | null>(null);

export function useChat(): Chat {
  const context = useContext(ChatContext);
  if (!context) throw new Error("useChat must be used inside ChatProvider");
  return context;
}

function applyEvent(message: ChatMessage, event: ChatStreamEvent): ChatMessage {
  switch (event.type) {
    case "start":
      return { ...message, modelProvider: event.model_provider, modelName: event.model_name };
    case "token":
      return { ...message, content: message.content + event.content };
    case "done":
      return {
        ...message,
        status: "done",
        sources: event.sources,
        metrics: event.metrics,
        modelProvider: event.model_provider || message.modelProvider,
        modelName: event.model_name || message.modelName,
      };
    case "error":
      return { ...message, status: "error", error: event.message || "An error occurred during generation." };
    default:
      return message;
  }
}

/** Failed answers are labelled as errors so the backend drops them from the model's context. */
function toHistory(message: ChatMessage) {
  return {
    role: message.role,
    content: message.status === "error" ? `Error: ${message.error}` : message.content,
  };
}

export function ChatProvider({ children }: { children: React.ReactNode }) {
  const { repositories, activeProvider } = useWorkspace();
  const preferences = usePreferences();
  const [chosenId, setChosenId] = useState<number | null>(null);
  const [threads, setThreads] = useState<Record<number, ChatMessage[]>>({});
  const [streamingRepositoryId, setStreamingRepositoryId] = useState<number | null>(null);
  const [providerChoice, setProvider] = useState<string | null>(null);
  const [topKChoice, setTopK] = useState<number | null>(null);
  const active = useRef<{ controller: AbortController; repositoryId: number } | null>(null);
  const sequence = useRef(0);

  const repositoryId = resolveRepositoryId(repositories, chosenId);
  const provider = providerChoice ?? activeProvider;
  const topK = topKChoice ?? preferences.assistantTopK;
  const messages = useMemo(
    () => (repositoryId === null ? [] : (threads[repositoryId] ?? [])),
    [threads, repositoryId],
  );

  const updateMessage = useCallback(
    (repository: number, id: string, change: (message: ChatMessage) => ChatMessage) => {
      setThreads((previous) => ({
        ...previous,
        [repository]: (previous[repository] ?? []).map((message) =>
          message.id === id ? change(message) : message,
        ),
      }));
    },
    [],
  );

  const stop = useCallback(() => {
    active.current?.controller.abort();
  }, []);

  const send = useCallback(
    (input: string) => {
      const question = input.trim();
      if (!question || repositoryId === null || active.current) return;

      const repository = repositoryId;
      const createdAt = Date.now();
      sequence.current += 1;
      const userId = `user-${sequence.current}`;
      const answerId = `assistant-${sequence.current}`;
      const history = messages.slice(-HISTORY_MESSAGES).map(toHistory);
      const controller = new AbortController();
      active.current = { controller, repositoryId: repository };

      setChosenId(repository);
      setStreamingRepositoryId(repository);
      setThreads((previous) => ({
        ...previous,
        [repository]: [
          ...(previous[repository] ?? []),
          { id: userId, role: "user", content: question, createdAt, status: "done" },
          {
            id: answerId,
            role: "assistant",
            content: "",
            createdAt,
            status: "streaming",
            modelProvider: provider ?? undefined,
          },
        ],
      }));

      const run = async () => {
        try {
          const response = await apiFetch(
            `/api/repositories/${repository}/chat`,
            postJson(
              {
                question,
                top_k: topK,
                stream: true,
                provider: provider ?? undefined,
                conversation_history: history.length > 0 ? history : undefined,
              },
              controller.signal,
            ),
          );
          await readChatStream(response, (events) => {
            if (controller.signal.aborted) return;
            updateMessage(repository, answerId, (message) => events.reduce(applyEvent, message));
          });
          updateMessage(repository, answerId, (message) =>
            message.status === "streaming"
              ? { ...message, status: "error", error: "The response ended before it was complete." }
              : message,
          );
        } catch (error) {
          updateMessage(repository, answerId, (message) =>
            controller.signal.aborted
              ? { ...message, status: "stopped" }
              : { ...message, status: "error", error: errorMessage(error, "Failed to generate an answer.") },
          );
        } finally {
          if (active.current?.controller === controller) {
            active.current = null;
            setStreamingRepositoryId(null);
          }
        }
      };
      void run();
    },
    [messages, provider, repositoryId, topK, updateMessage],
  );

  const clear = useCallback(() => {
    if (repositoryId === null) return;
    if (active.current?.repositoryId === repositoryId) {
      active.current.controller.abort();
      active.current = null;
      setStreamingRepositoryId(null);
    }
    setThreads((previous) => ({ ...previous, [repositoryId]: [] }));
  }, [repositoryId]);

  const value = useMemo<Chat>(
    () => ({
      repositoryId,
      selectRepository: setChosenId,
      messages,
      streamingRepositoryId,
      provider,
      setProvider,
      topK,
      setTopK,
      send,
      stop,
      clear,
    }),
    [repositoryId, messages, streamingRepositoryId, provider, topK, send, stop, clear],
  );

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>;
}
