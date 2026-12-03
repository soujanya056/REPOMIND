"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  CircleUserRoundIcon,
  PanelLeftCloseIcon,
  PanelLeftOpenIcon,
  XIcon,
  ZapIcon,
} from "@/components/icons";
import { useBackendStatus } from "./backend-status";
import { isActive, NAV_ITEMS } from "./nav-items";

export function Sidebar({
  collapsed,
  mobileOpen,
  onToggleCollapsed,
  onCloseMobile,
}: {
  collapsed: boolean;
  mobileOpen: boolean;
  onToggleCollapsed: () => void;
  onCloseMobile: () => void;
}) {
  const pathname = usePathname();
  const status = useBackendStatus();
  const StatusIcon = status.icon;
  // Collapsing applies to desktop only; the mobile drawer always shows labels.
  const hideWhenCollapsed = collapsed ? "lg:sr-only" : "";

  return (
    <>
      {mobileOpen && (
        <div aria-hidden="true" onClick={onCloseMobile} className="fixed inset-0 z-30 bg-ink/30 lg:hidden" />
      )}
      <aside
        id="app-sidebar"
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-line bg-surface transition-[width,translate,visibility] duration-200 lg:visible lg:translate-x-0 ${
          mobileOpen ? "visible translate-x-0 shadow-raised" : "invisible -translate-x-full"
        } ${collapsed ? "lg:w-[4.5rem]" : "lg:w-64"}`}
      >
        <div className={`flex h-16 shrink-0 items-center gap-2.5 border-b border-line px-4 ${collapsed ? "lg:justify-center lg:px-0" : ""}`}>
          <Link href="/" onClick={onCloseMobile} className="flex items-center gap-2.5 rounded-lg" title="RepoMind">
            <span className="flex size-9 items-center justify-center rounded-lg bg-primary text-white">
              <ZapIcon className="size-[18px]" />
            </span>
            <span className={`text-[15px] font-semibold tracking-tight text-ink ${hideWhenCollapsed}`}>RepoMind</span>
          </Link>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation"
            className="ml-auto rounded-md p-1.5 text-muted hover:bg-subtle hover:text-ink lg:hidden"
          >
            <XIcon />
          </button>
        </div>

        <nav aria-label="Main" className="flex-1 space-y-1 overflow-y-auto p-3">
          {NAV_ITEMS.map(({ href, label, icon: IconComponent }) => {
            const active = isActive(pathname, href);
            return (
              <Link
                key={href}
                href={href}
                onClick={onCloseMobile}
                aria-current={active ? "page" : undefined}
                title={collapsed ? label : undefined}
                className={`relative flex h-10 items-center gap-3 rounded-lg px-3 text-sm font-medium transition-colors ${
                  active
                    ? "bg-primary-soft text-primary-hover before:absolute before:inset-y-2 before:-left-3 before:w-[3px] before:rounded-r before:bg-primary"
                    : "text-ink-soft hover:bg-subtle hover:text-ink"
                } ${collapsed ? "lg:justify-center lg:px-0" : ""}`}
              >
                <IconComponent className="size-[18px]" />
                <span className={`truncate ${hideWhenCollapsed}`}>{label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="space-y-2 border-t border-line p-3">
          <button
            type="button"
            onClick={onToggleCollapsed}
            aria-expanded={!collapsed}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className={`hidden h-9 w-full items-center gap-3 rounded-lg px-3 text-[13px] font-medium text-muted hover:bg-subtle hover:text-ink lg:flex ${collapsed ? "lg:justify-center lg:px-0" : ""}`}
          >
            {collapsed ? <PanelLeftOpenIcon /> : <PanelLeftCloseIcon />}
            <span className={hideWhenCollapsed}>{collapsed ? "Expand sidebar" : "Collapse sidebar"}</span>
          </button>
          <Link
            href="/settings"
            onClick={onCloseMobile}
            title={`Local workspace. ${status.label}`}
            className={`flex items-center gap-3 rounded-lg border border-line p-2.5 hover:bg-canvas ${collapsed ? "lg:justify-center lg:border-0 lg:p-1.5" : ""}`}
          >
            <span className="relative">
              <CircleUserRoundIcon className="size-7 text-muted" />
              <span className="absolute -bottom-1 -right-1 rounded-full bg-surface p-px">
                <StatusIcon className={`size-3.5 ${status.color}`} />
              </span>
            </span>
            <span className={`min-w-0 ${hideWhenCollapsed}`}>
              <span className="block truncate text-[13px] font-medium text-ink">Local workspace</span>
              <span className="block truncate text-xs text-muted">{status.label}</span>
            </span>
          </Link>
        </div>
      </aside>
    </>
  );
}
