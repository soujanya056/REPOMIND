"use client";

import { AppShell } from "@/components/shell/app-shell";
import { ChatProvider } from "@/providers/chat-provider";
import { SearchProvider } from "@/providers/search-provider";
import { WorkspaceProvider } from "@/providers/workspace-provider";

/**
 * State lives above the routes so conversations, search results and running
 * imports survive navigation between pages.
 */
export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <WorkspaceProvider>
      <SearchProvider>
        <ChatProvider>
          <AppShell>{children}</AppShell>
        </ChatProvider>
      </SearchProvider>
    </WorkspaceProvider>
  );
}
