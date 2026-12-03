"use client";

import { CircleCheckIcon, LoaderCircleIcon, TriangleAlertIcon } from "@/components/icons";
import { useWorkspace } from "@/providers/workspace-provider";

export function useBackendStatus() {
  const { backend } = useWorkspace();
  if (backend.connection === "checking") {
    return { label: "Checking backend", icon: LoaderCircleIcon, color: "text-muted animate-spin" };
  }
  if (backend.connection === "online") {
    const latency = backend.latency === null ? "" : ` · ${backend.latency} ms`;
    return { label: `Backend online${latency}`, icon: CircleCheckIcon, color: "text-primary" };
  }
  return { label: "Backend offline", icon: TriangleAlertIcon, color: "text-warn-ink" };
}

export function BackendStatus() {
  const { label, icon: IconComponent, color } = useBackendStatus();
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-ink-soft">
      <IconComponent className={`size-3.5 ${color}`} />
      <span className="whitespace-nowrap">{label}</span>
    </span>
  );
}
