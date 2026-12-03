"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useId, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import {
  BookOpenIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  CircleUserRoundIcon,
  MenuIcon,
  RefreshCwIcon,
  SearchIcon,
  SettingsIcon,
} from "@/components/icons";
import { RepositorySelect } from "@/components/repositories/repository-select";
import { API_URL } from "@/lib/api";
import { useChat } from "@/providers/chat-provider";
import { useSearch } from "@/providers/search-provider";
import { useWorkspace } from "@/providers/workspace-provider";
import { BackendStatus } from "./backend-status";
import { isActive, NAV_ITEMS } from "./nav-items";

const noSubscription = () => () => {};
const isApplePlatform = () => /Mac|iPhone|iPad/.test(navigator.platform);

/** Opens Semantic Search and focuses its input. Also bound to Ctrl/⌘ + K. */
function SearchShortcut() {
  const router = useRouter();
  const { requestFocus } = useSearch();
  const apple = useSyncExternalStore(noSubscription, isApplePlatform, () => false);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        requestFocus();
        router.push("/search");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [requestFocus, router]);

  return (
    <Link
      href="/search"
      onClick={requestFocus}
      aria-label="Search code"
      className="hidden h-9 items-center gap-2 rounded-lg border border-line bg-canvas px-2.5 text-[13px] text-muted hover:border-line-strong hover:text-ink sm:flex"
    >
      <SearchIcon />
      <span className="hidden xl:inline">Search code</span>
      <kbd className="hidden rounded border border-line bg-surface px-1.5 font-mono text-[11px] md:inline">
        {apple ? "⌘ K" : "Ctrl K"}
      </kbd>
    </Link>
  );
}

function ProfileMenu() {
  const { checkBackend } = useWorkspace();
  const [open, setOpen] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const menuId = useId();
  const pathname = usePathname();
  const [openedOn, setOpenedOn] = useState(pathname);

  // Close the menu after navigating.
  if (openedOn !== pathname) {
    setOpenedOn(pathname);
    setOpen(false);
  }

  useLayoutEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!container.current?.contains(event.target as Node)) setOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        button.current?.focus();
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const itemClasses =
    "flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-sm text-ink-soft hover:bg-subtle hover:text-ink";

  return (
    <div ref={container} className="relative">
      <button
        ref={button}
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        aria-controls={menuId}
        aria-label="Profile menu"
        className="flex h-9 items-center gap-1 rounded-lg px-1.5 text-muted hover:bg-subtle hover:text-ink"
      >
        <CircleUserRoundIcon className="size-6" />
        <ChevronDownIcon className="hidden size-3.5 sm:block" />
      </button>
      {open && (
        <div
          id={menuId}
          className="absolute right-0 top-11 z-30 w-64 animate-page rounded-xl border border-line bg-surface p-1.5 shadow-raised"
        >
          <div className="border-b border-line px-2.5 pb-2.5 pt-1.5">
            <p className="text-sm font-semibold text-ink">Local workspace</p>
            <p className="mb-2 text-xs text-muted">No sign-in configured</p>
            <BackendStatus />
          </div>
          <div className="pt-1.5">
            <Link href="/settings" onClick={() => setOpen(false)} className={itemClasses}>
              <SettingsIcon />
              Settings
            </Link>
            <a href={`${API_URL}/docs`} target="_blank" rel="noreferrer" className={itemClasses}>
              <BookOpenIcon />
              API documentation
            </a>
            <button type="button" onClick={() => void checkBackend()} className={itemClasses}>
              <RefreshCwIcon />
              Check backend connection
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function SearchRepository() {
  const { repositoryId, selectRepository } = useSearch();
  return <RepositorySelect label="Repository to search" value={repositoryId} onChange={selectRepository} />;
}

function AssistantRepository() {
  const { repositoryId, selectRepository } = useChat();
  return <RepositorySelect label="Repository context" value={repositoryId} onChange={selectRepository} />;
}

export function TopBar({ onOpenNavigation, navigationOpen }: { onOpenNavigation: () => void; navigationOpen: boolean }) {
  const pathname = usePathname();
  const title = NAV_ITEMS.find((item) => isActive(pathname, item.href))?.label ?? "Not found";
  const selector = pathname === "/search" ? <SearchRepository /> : pathname === "/assistant" ? <AssistantRepository /> : null;

  return (
    <header className="sticky top-0 z-20 flex h-16 shrink-0 items-center gap-3 border-b border-line bg-surface px-4 sm:px-6">
      <button
        type="button"
        onClick={onOpenNavigation}
        aria-label="Open navigation"
        aria-controls="app-sidebar"
        aria-expanded={navigationOpen}
        className="-ml-1 rounded-md p-1.5 text-ink-soft hover:bg-subtle lg:hidden"
      >
        <MenuIcon className="size-5" />
      </button>

      {/* On small screens the page's own heading names it, leaving room for the selector. */}
      <div className={`min-w-0 ${selector ? "hidden md:block" : ""}`}>
        <nav aria-label="Breadcrumb">
          <ol className="flex items-center gap-1 text-xs text-muted">
            <li>
              <Link href="/" className="rounded hover:text-ink">
                RepoMind
              </Link>
            </li>
            <li aria-hidden="true">
              <ChevronRightIcon className="size-3" />
            </li>
            <li aria-current="page" className="truncate">
              {title}
            </li>
          </ol>
        </nav>
        <p className="truncate text-sm font-semibold text-ink">{title}</p>
      </div>

      <div className="ml-auto flex min-w-0 flex-1 items-center justify-end gap-2">
        {selector && <div className="min-w-0 flex-1 md:max-w-80">{selector}</div>}
        <SearchShortcut />
        <ProfileMenu />
      </div>
    </header>
  );
}
