"use client";

import { useCallback, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/feedback";
import { API_URL, IS_LOCAL_BACKEND } from "@/lib/api";
import { updatePreferences, usePreferences } from "@/lib/preferences";
import { useWorkspace } from "@/providers/workspace-provider";
import { Sidebar } from "./sidebar";
import { TopBar } from "./top-bar";

function OfflineNotice() {
  const { backend, checkBackend } = useWorkspace();
  if (backend.connection !== "offline") return null;

  return (
    <div className="border-b border-line bg-surface px-4 py-3 sm:px-6">
      <Alert
        tone="error"
        title="The RepoMind backend is unavailable"
        action={
          <Button variant="secondary" size="sm" onClick={() => void checkBackend()}>
            Retry connection
          </Button>
        }
      >
        <p>
          {backend.error} Expected backend endpoint: <span className="font-mono">{API_URL}</span>.{" "}
          {IS_LOCAL_BACKEND
            ? "Please verify that your local backend server is running and retry."
            : "Hosted backend instances may take up to a minute to wake from idle. Please retry in a few seconds."}
        </p>
      </Alert>
    </div>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const { sidebarCollapsed } = usePreferences();
  const [mobileOpen, setMobileOpen] = useState(false);
  const closeMobile = useCallback(() => setMobileOpen(false), []);

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") closeMobile();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen, closeMobile]);

  return (
    <div className="min-h-dvh">
      <a
        href="#main-content"
        className="sr-only z-50 rounded-md bg-primary px-3 py-2 text-sm font-medium text-white focus:not-sr-only focus:fixed focus:left-3 focus:top-3"
      >
        Skip to content
      </a>
      <Sidebar
        collapsed={sidebarCollapsed}
        mobileOpen={mobileOpen}
        onCloseMobile={closeMobile}
        onToggleCollapsed={() => updatePreferences({ sidebarCollapsed: !sidebarCollapsed })}
      />
      <div
        // While the mobile drawer is open the page behind it is not interactive.
        inert={mobileOpen}
        className={`flex min-h-dvh min-w-0 flex-col transition-[padding] duration-200 ${sidebarCollapsed ? "lg:pl-[4.5rem]" : "lg:pl-64"}`}
      >
        <TopBar onOpenNavigation={() => setMobileOpen(true)} navigationOpen={mobileOpen} />
        <OfflineNotice />
        <main id="main-content" tabIndex={-1} className="flex min-h-0 flex-1 flex-col outline-none">
          {children}
        </main>
      </div>
    </div>
  );
}
