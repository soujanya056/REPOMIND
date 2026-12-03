import { LoaderCircleIcon, type Icon } from "@/components/icons";

type Variant = "primary" | "secondary" | "ghost";
type Size = "sm" | "md" | "lg";

const BASE =
  "inline-flex shrink-0 items-center justify-center gap-2 rounded-lg font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50";

const VARIANTS: Record<Variant, string> = {
  primary: "bg-primary text-white shadow-card enabled:hover:bg-primary-hover [a&]:hover:bg-primary-hover",
  secondary:
    "border border-line bg-surface text-ink-soft shadow-card enabled:hover:border-line-strong enabled:hover:bg-canvas [a&]:hover:border-line-strong [a&]:hover:bg-canvas",
  ghost: "text-ink-soft enabled:hover:bg-subtle [a&]:hover:bg-subtle",
};

const SIZES: Record<Size, string> = {
  sm: "h-8 px-3 text-[13px]",
  md: "h-10 px-4 text-sm",
  lg: "h-12 px-5 text-sm",
};

export function buttonClasses(variant: Variant = "primary", size: Size = "md", className = "") {
  return `${BASE} ${VARIANTS[variant]} ${SIZES[size]} ${className}`;
}

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
  icon?: Icon;
  loading?: boolean;
}

export function Button({
  variant,
  size,
  icon: IconComponent,
  loading = false,
  className,
  children,
  type = "button",
  disabled,
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={buttonClasses(variant, size, className)}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      {...props}
    >
      {loading ? <Spinner /> : IconComponent ? <IconComponent /> : null}
      {children}
    </button>
  );
}

export function Spinner({ className = "size-4" }: { className?: string }) {
  return <LoaderCircleIcon className={`animate-spin ${className}`} />;
}
