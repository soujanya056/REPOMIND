import { CircleAlertIcon, CircleCheckIcon, InfoIcon, TriangleAlertIcon, type Icon } from "@/components/icons";

type AlertTone = "info" | "success" | "warning" | "error";

/* Tone is carried by icon and wording first; colour is secondary. */
const ALERTS: Record<AlertTone, { icon: Icon; box: string; iconColor: string }> = {
  info: { icon: InfoIcon, box: "border-line bg-canvas", iconColor: "text-muted" },
  success: { icon: CircleCheckIcon, box: "border-primary-line bg-primary-soft", iconColor: "text-primary" },
  warning: { icon: TriangleAlertIcon, box: "border-warn-line bg-warn-soft", iconColor: "text-warn-ink" },
  error: { icon: CircleAlertIcon, box: "border-warn bg-warn-soft", iconColor: "text-warn-ink" },
};

export function Alert({
  tone = "info",
  title,
  children,
  action,
  className = "",
}: {
  tone?: AlertTone;
  title: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}) {
  const { icon: IconComponent, box, iconColor } = ALERTS[tone];
  return (
    <div
      role={tone === "error" ? "alert" : "status"}
      className={`flex flex-col gap-3 rounded-lg border p-4 sm:flex-row sm:items-start ${box} ${className}`}
    >
      <div className="flex min-w-0 flex-1 gap-3">
        <IconComponent className={`mt-0.5 size-4 ${iconColor}`} />
        <div className="min-w-0 flex-1 text-sm">
          <p className="font-medium text-ink">{title}</p>
          {children && <div className="mt-1 break-words text-[13px] text-ink-soft">{children}</div>}
        </div>
      </div>
      {action}
    </div>
  );
}

export function EmptyState({
  icon: IconComponent,
  title,
  children,
  action,
  className = "",
}: {
  icon: Icon;
  title: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`flex flex-col items-center rounded-xl border border-dashed border-line-strong bg-surface px-6 py-12 text-center ${className}`}
    >
      <span className="flex size-11 items-center justify-center rounded-xl border border-primary-line bg-primary-soft text-primary">
        <IconComponent className="size-5" />
      </span>
      <h2 className="mt-4 text-sm font-semibold text-ink">{title}</h2>
      {children && <div className="mt-1 max-w-md text-sm text-muted">{children}</div>}
      {action && <div className="mt-5 flex flex-wrap justify-center gap-2">{action}</div>}
    </div>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div aria-hidden="true" className={`animate-pulse rounded-md bg-line/70 ${className}`} />;
}

type BadgeTone = "neutral" | "primary" | "accent" | "warn";

const BADGES: Record<BadgeTone, string> = {
  neutral: "border-line bg-canvas text-ink-soft",
  primary: "border-primary-line bg-primary-soft text-primary-hover",
  accent: "border-accent/30 bg-accent-soft text-accent-ink",
  warn: "border-warn-line bg-warn-soft text-warn-ink",
};

export function Badge({
  tone = "neutral",
  icon: IconComponent,
  children,
  title,
}: {
  tone?: BadgeTone;
  icon?: Icon;
  children: React.ReactNode;
  title?: string;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1 whitespace-nowrap rounded-md border px-2 py-0.5 text-xs font-medium ${BADGES[tone]}`}
    >
      {IconComponent && <IconComponent className="size-3" />}
      {children}
    </span>
  );
}
