"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { FileTextIcon, FolderGit2Icon, SparklesIcon, Trash2Icon, XIcon } from "@/components/icons";
import { Button, buttonClasses } from "@/components/ui/button";
import { Drawer } from "@/components/ui/drawer";
import { Alert, EmptyState } from "@/components/ui/feedback";
import { LabelledSelect } from "@/components/ui/form";
import { ASSISTANT_TOP_K_OPTIONS } from "@/lib/preferences";
import { fullName, isParseable, isSearchable, setupNotice } from "@/lib/repositories";
import { useChat } from "@/providers/chat-provider";
import { useWorkspace } from "@/providers/workspace-provider";
import { Composer } from "./composer";
import { Message } from "./message";
import { PROVIDER_NAMES, ProviderPicker } from "./provider-picker";
import { SourceDetails } from "./source-details";

const SUGGESTIONS = [
  "Explain the architecture of this repository",
  "Summarize the main functionality of this project",
  "How does the core workflow work?",
  "Which functions handle database or API calls?",
];

const WIDE_SCREEN = "(min-width: 1280px)";

function subscribeToWidth(listener: () => void) {
  const query = window.matchMedia(WIDE_SCREEN);
  query.addEventListener("change", listener);
  return () => query.removeEventListener("change", listener);
}

export function AssistantView() {
  const { repositories, repositoriesStatus, providers } = useWorkspace();
  const chat = useChat();
  const { messages, send } = chat;
  const repository = repositories.find((item) => item.id === chat.repositoryId);
  const searchable = repository ? isSearchable(repository) : false;
  const notice = repository ? setupNotice(repository) : null;
  const streaming = chat.streamingRepositoryId !== null;
  const streamingHere = streaming && chat.streamingRepositoryId === chat.repositoryId;
  const providerInfo = providers.find((item) => item.provider === chat.provider);
  const wide = useSyncExternalStore(
    subscribeToWidth,
    () => window.matchMedia(WIDE_SCREEN).matches,
    () => false,
  );

  const [inspected, setInspected] = useState<{ messageId: string; index: number } | null>(null);
  // Resolved against the visible conversation, so switching or clearing it closes the panel.
  const source = inspected
    ? messages.find((message) => message.id === inspected.messageId)?.sources?.[inspected.index]
    : undefined;
  const inspect = useCallback(
    (messageId: string, index: number) => setInspected({ messageId, index }),
    [setInspected]
  );
  const scroller = useRef<HTMLDivElement>(null);
  const followOutput = useRef(true);

  useEffect(() => {
    const element = scroller.current;
    if (element && followOutput.current) element.scrollTop = element.scrollHeight;
  }, [messages]);

  const ask = useCallback(
    (question: string) => {
      followOutput.current = true;
      send(question);
    },
    [send],
  );

  const last = messages[messages.length - 1];
  const previous = messages[messages.length - 2];
  const retry = last?.status === "error" && previous?.role === "user" ? () => ask(previous.content) : undefined;
  const canAsk = Boolean(repository) && searchable;

  return (
    <div className="flex h-[calc(100dvh-4rem)] min-h-[32rem] animate-page">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line bg-surface px-4 py-2.5 sm:px-6">
          <div className="min-w-0 flex-1 basis-32">
            <h1 className="text-base font-semibold text-ink">Ask AI</h1>
            <p className="truncate text-xs text-muted">
              {repository ? `Answers grounded in ${fullName(repository)}` : "Choose a repository to begin"}
            </p>
          </div>
          <ProviderPicker />
          <LabelledSelect
            label="Context"
            title="How many code chunks are retrieved for each question"
            value={chat.topK}
            onChange={(event) => chat.setTopK(Number(event.target.value))}
          >
            {ASSISTANT_TOP_K_OPTIONS.map((option) => (
              <option key={option} value={option}>
                {option} chunks
              </option>
            ))}
          </LabelledSelect>
          <Button
            variant="ghost"
            size="sm"
            icon={Trash2Icon}
            disabled={messages.length === 0}
            aria-label="Clear conversation"
            title="Clear conversation"
            onClick={() => {
              setInspected(null);
              chat.clear();
            }}
          >
            Clear
          </Button>
        </div>

        <div
          ref={scroller}
          onScroll={(event) => {
            const element = event.currentTarget;
            followOutput.current = element.scrollHeight - element.scrollTop - element.clientHeight < 80;
          }}
          className="min-h-0 flex-1 overflow-y-auto"
        >
          <div className="mx-auto w-full max-w-3xl space-y-4 px-4 py-6 sm:px-6">
            {repositoriesStatus === "ready" && repositories.length === 0 && (
              <EmptyState
                icon={FolderGit2Icon}
                title="Import a repository to ask questions"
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

            {providerInfo && !providerInfo.is_available && (
              <Alert
                tone="warning"
                title={`${PROVIDER_NAMES[providerInfo.provider] ?? providerInfo.provider} is not available`}
                action={
                  <Link href="/settings" className={buttonClasses("secondary", "sm")}>
                    Provider settings
                  </Link>
                }
              >
                {providerInfo.error || "Configure it in backend/.env, or choose another provider."}
              </Alert>
            )}

            {messages.length === 0 ? (
              canAsk && (
                <div className="py-10 text-center">
                  <span className="mx-auto flex size-12 items-center justify-center rounded-xl bg-primary text-white">
                    <SparklesIcon className="size-6" />
                  </span>
                  <h2 className="mt-4 text-lg font-semibold text-ink">What would you like to understand?</h2>
                  <p className="mx-auto mt-1 max-w-md text-sm text-muted">
                    Ask about architecture, functions or behaviour. Answers cite the code chunks they were drawn from.
                  </p>
                  <div className="mx-auto mt-6 grid max-w-xl gap-2 sm:grid-cols-2">
                    {SUGGESTIONS.map((suggestion) => (
                      <button
                        key={suggestion}
                        type="button"
                        disabled={streaming}
                        onClick={() => ask(suggestion)}
                        className="rounded-lg border border-line bg-surface p-3 text-left text-[13px] text-ink-soft shadow-card hover:border-primary-line hover:bg-primary-soft disabled:opacity-50"
                      >
                        {suggestion}
                      </button>
                    ))}
                  </div>
                </div>
              )
            ) : (
              <ol aria-label="Conversation" className="space-y-6">
                {messages.map((message) => (
                  <Message
                    key={message.id}
                    message={message}
                    repository={repository}
                    activeChunkId={source && inspected?.messageId === message.id ? source.chunk_id : null}
                    onInspect={inspect}
                    onRetry={message === last && !streaming ? retry : undefined}
                  />
                ))}
              </ol>
            )}
          </div>
        </div>

        <div className="border-t border-line bg-canvas px-4 py-3 sm:px-6">
          <div className="mx-auto w-full max-w-3xl">
            {streaming && !streamingHere && (
              <p role="status" className="mb-2 text-xs text-muted">
                An answer is still being generated for another repository. You can ask here once it finishes.
              </p>
            )}
            <Composer
              disabled={!canAsk}
              streaming={streamingHere}
              placeholder={
                canAsk
                  ? "Ask about this codebase…"
                  : repository && !isParseable(repository)
                    ? "Ask AI is unavailable for this repository"
                    : "Select a repository with embeddings"
              }
              onSend={ask}
              onStop={chat.stop}
            />
          </div>
        </div>
        <p aria-live="polite" className="sr-only">
          {streamingHere ? "Generating an answer" : last?.status === "done" && last.role === "assistant" ? "Answer complete" : ""}
        </p>
      </div>

      {wide && (
        <aside aria-label="Source inspector" className="flex w-[27rem] shrink-0 flex-col border-l border-line bg-surface">
          <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
            <h2 className="text-sm font-semibold text-ink">Source inspector</h2>
            {source && (
              <button
                type="button"
                onClick={() => setInspected(null)}
                aria-label="Close source"
                className="rounded-md p-1 text-muted hover:bg-subtle hover:text-ink"
              >
                <XIcon />
              </button>
            )}
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto p-5">
            {source && chat.repositoryId !== null ? (
              <SourceDetails
                key={source.chunk_id}
                repositoryId={chat.repositoryId}
                repository={repository}
                source={source}
              />
            ) : (
              <div className="px-4 py-12 text-center">
                <FileTextIcon className="mx-auto size-6 text-muted" />
                <p className="mt-3 text-sm text-muted">
                  Select a citation or source in an answer to read the code behind it.
                </p>
              </div>
            )}
          </div>
        </aside>
      )}

      {!wide && source && chat.repositoryId !== null && (
        <Drawer title={`Source ${inspected!.index + 1}`} onClose={() => setInspected(null)}>
          <SourceDetails repositoryId={chat.repositoryId} repository={repository} source={source} />
        </Drawer>
      )}
    </div>
  );
}
