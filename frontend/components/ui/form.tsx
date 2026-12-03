import { ChevronDownIcon, type Icon } from "@/components/icons";

export const CONTROL_CLASSES =
  "w-full rounded-lg border border-line bg-surface text-sm text-ink shadow-card transition-colors placeholder:text-muted hover:border-line-strong focus:border-primary disabled:cursor-not-allowed disabled:bg-subtle disabled:text-muted";

export function Input({
  icon: IconComponent,
  className = "",
  ...props
}: React.InputHTMLAttributes<HTMLInputElement> & { icon?: Icon }) {
  return (
    <div className={`relative ${className}`}>
      {IconComponent && (
        <IconComponent className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted" />
      )}
      <input className={`${CONTROL_CLASSES} h-10 ${IconComponent ? "pl-9" : "pl-3"} pr-3`} {...props} />
    </div>
  );
}

export function Select({ className = "", children, ...props }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <div className={`relative ${className}`}>
      <select className={`${CONTROL_CLASSES} h-9 appearance-none truncate pl-3 pr-8`} {...props}>
        {children}
      </select>
      <ChevronDownIcon className="pointer-events-none absolute right-2.5 top-1/2 size-4 -translate-y-1/2 text-muted" />
    </div>
  );
}

/** A compact "Label: [select]" control for filter bars. */
export function LabelledSelect({
  label,
  className = "",
  ...props
}: React.SelectHTMLAttributes<HTMLSelectElement> & { label: string }) {
  return (
    <label className={`flex items-center gap-2 text-[13px] text-muted ${className}`}>
      <span className="whitespace-nowrap">{label}</span>
      <Select className="min-w-28 flex-1" {...props} />
    </label>
  );
}
