"use client";

import { useCallback, useEffect, useState } from "react";
import {
  CircleCheckIcon,
  CircleDashedIcon,
  ExternalLinkIcon,
  RefreshCwIcon,
  TriangleAlertIcon,
} from "@/components/icons";
import { PROVIDER_NAMES } from "@/components/assistant/provider-picker";
import { useBackendStatus } from "@/components/shell/backend-status";
import { Button, buttonClasses } from "@/components/ui/button";
import { Alert, Badge, Skeleton } from "@/components/ui/feedback";
import { LabelledSelect } from "@/components/ui/form";
import { PageContainer, PageHeader, Section } from "@/components/ui/layout";
import { API_URL, apiJson, errorMessage, IS_LOCAL_BACKEND } from "@/lib/api";
import { formatTime } from "@/lib/format";
import {
  ASSISTANT_TOP_K_OPTIONS,
  SEARCH_TOP_K_OPTIONS,
  updatePreferences,
  usePreferences,
} from "@/lib/preferences";
import type { DatabaseHealthResponse } from "@/lib/types";
import { useChat } from "@/providers/chat-provider";
import { useWorkspace } from "@/providers/workspace-provider";

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
      <dt className="text-[13px] text-muted">{label}</dt>
      <dd className="min-w-0 break-all text-sm text-ink sm:text-right">{children}</dd>
    </div>
  );
}

function Connection() {
  const { backend, checkBackend } = useWorkspace();
  const status = useBackendStatus();
  const StatusIcon = status.icon;

  return (
    <Section
      title="Backend connection"
      description="Checked automatically every 30 seconds."
      actions={
        <Button
          variant="secondary"
          size="sm"
          icon={RefreshCwIcon}
          loading={backend.connection === "checking"}
          onClick={() => void checkBackend()}
        >
          Check now
        </Button>
      }
    >
      <dl className="divide-y divide-line">
        <Row label="Status">
          <span className="inline-flex items-center gap-1.5">
            <StatusIcon className={`size-4 ${status.color}`} />
            {status.label}
          </span>
        </Row>
        <Row label="API address">
          <span className="font-mono text-[13px]">{API_URL}</span>
        </Row>
        <Row label="Service">{backend.service ?? "Unknown"}</Row>
        <Row label="Last checked">{backend.lastChecked ? formatTime(backend.lastChecked) : "Not yet"}</Row>
      </dl>
      {backend.connection === "offline" && (
        <Alert tone="warning" title={IS_LOCAL_BACKEND ? "Local backend unreachable" : "Backend unreachable"} className="mt-3">
          <p className="text-xs">
            {IS_LOCAL_BACKEND
              ? `Could not reach the local backend server at ${API_URL}. Verify it is running and click Check now.`
              : `Could not reach the deployed backend at ${API_URL}. Free-tier hosts may need up to a minute to wake from sleep before responding.`}
          </p>
        </Alert>
      )}
      <div className="mt-4 flex flex-wrap gap-2">
        {[
          { href: `${API_URL}/docs`, label: "API documentation" },
          { href: `${API_URL}/api/health`, label: "Open /api/health" },
        ].map((link) => (
          <a key={link.href} href={link.href} target="_blank" rel="noreferrer" className={buttonClasses("secondary", "sm")}>
            {link.label}
            <ExternalLinkIcon />
          </a>
        ))}
      </div>
    </Section>
  );
}

type DatabaseState =
  | { status: "loading" }
  | { status: "done"; health: DatabaseHealthResponse }
  | { status: "error"; message: string };

const loadDatabaseHealth = (): Promise<DatabaseState> =>
  apiJson<DatabaseHealthResponse>("/api/health/db").then(
    (health) => ({ status: "done", health }),
    (error: unknown) => ({ status: "error", message: errorMessage(error, "Database check failed.") }),
  );

function Database() {
  const [state, setState] = useState<DatabaseState>({ status: "loading" });

  useEffect(() => {
    let active = true;
    void loadDatabaseHealth().then((next) => {
      if (active) setState(next);
    });
    return () => {
      active = false;
    };
  }, []);

  const recheck = useCallback(async () => {
    setState({ status: "loading" });
    setState(await loadDatabaseHealth());
  }, []);

  const healthy = state.status === "done" && state.health.status === "healthy";

  return (
    <Section
      title="Database"
      description="PostgreSQL connectivity as reported by the backend."
      actions={
        <Button variant="secondary" size="sm" icon={RefreshCwIcon} loading={state.status === "loading"} onClick={() => void recheck()}>
          Check now
        </Button>
      }
    >
      {state.status === "loading" ? (
        <Skeleton className="h-12 w-full" />
      ) : state.status === "error" ? (
        <Alert tone="error" title="Database status is unavailable">
          {state.message}
        </Alert>
      ) : (
        <Alert tone={healthy ? "success" : "error"} title={healthy ? "Database connected" : "Database problem"}>
          {state.health.error ?? `Connection state: ${state.health.database}.`}
        </Alert>
      )}
    </Section>
  );
}

function Providers() {
  const { providers, activeProvider, refreshProviders } = useWorkspace();
  const { provider: selected, setProvider } = useChat();
  const [refreshing, setRefreshing] = useState(false);

  return (
    <Section
      title="AI providers"
      description="API keys are configured in backend/.env and are never sent to the browser."
      actions={
        <Button
          variant="secondary"
          size="sm"
          icon={RefreshCwIcon}
          loading={refreshing}
          onClick={async () => {
            setRefreshing(true);
            await refreshProviders();
            setRefreshing(false);
          }}
        >
          Refresh
        </Button>
      }
    >
      {providers.length === 0 ? (
        <p className="text-sm text-muted">Provider information appears once the backend is reachable.</p>
      ) : (
        <ul className="divide-y divide-line">
          {providers.map((info) => {
            const name = PROVIDER_NAMES[info.provider] ?? info.provider;
            return (
              <li key={info.provider} className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-ink">{name}</span>
                    {info.is_available ? (
                      <Badge tone="primary" icon={CircleCheckIcon}>
                        Available
                      </Badge>
                    ) : info.configured ? (
                      <Badge tone="warn" icon={TriangleAlertIcon}>
                        Unavailable
                      </Badge>
                    ) : (
                      <Badge icon={CircleDashedIcon}>Not set up</Badge>
                    )}
                    {info.provider === activeProvider && <Badge tone="accent">Backend default</Badge>}
                  </div>
                  <p className="mt-0.5 break-all font-mono text-xs text-muted">{info.model}</p>
                  {info.error && <p className="mt-1 break-words text-xs text-warn-ink">{info.error}</p>}
                </div>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={!info.is_available || selected === info.provider}
                  aria-label={selected === info.provider ? `${name} is in use` : `Use ${name} in Ask AI`}
                  onClick={() => setProvider(info.provider)}
                >
                  {selected === info.provider ? "In use" : "Use in Ask AI"}
                </Button>
              </li>
            );
          })}
        </ul>
      )}
    </Section>
  );
}

function PreferencesSection() {
  const preferences = usePreferences();

  return (
    <Section title="Interface preferences" description="Saved in this browser.">
      <div className="space-y-3">
        <LabelledSelect
          className="flex-wrap justify-between"
          label="Default number of search results"
          value={preferences.searchTopK}
          onChange={(event) => updatePreferences({ searchTopK: Number(event.target.value) })}
        >
          {SEARCH_TOP_K_OPTIONS.map((option) => (
            <option key={option} value={option}>
              Top {option}
            </option>
          ))}
        </LabelledSelect>
        <LabelledSelect
          className="flex-wrap justify-between"
          label="Default Ask AI context"
          value={preferences.assistantTopK}
          onChange={(event) => updatePreferences({ assistantTopK: Number(event.target.value) })}
        >
          {ASSISTANT_TOP_K_OPTIONS.map((option) => (
            <option key={option} value={option}>
              {option} chunks
            </option>
          ))}
        </LabelledSelect>
        <label className="hidden items-center justify-between gap-3 text-[13px] text-muted lg:flex">
          Collapse the sidebar
          <input
            type="checkbox"
            checked={preferences.sidebarCollapsed}
            onChange={(event) => updatePreferences({ sidebarCollapsed: event.target.checked })}
            className="size-4 accent-primary"
          />
        </label>
        <p className="border-t border-line pt-3 text-xs text-muted">
          A value chosen on the Search or Ask AI page applies until you reload.
        </p>
      </div>
    </Section>
  );
}

export function SettingsView() {
  return (
    <PageContainer className="!max-w-5xl">
      <PageHeader title="Settings" description="Connection status, AI providers and interface preferences." />
      <div className="grid items-start gap-6 lg:grid-cols-2">
        <div className="min-w-0 space-y-6">
          <Connection />
          <Database />
        </div>
        <div className="min-w-0 space-y-6">
          <Providers />
          <PreferencesSection />
        </div>
      </div>
    </PageContainer>
  );
}
