import type { ButtonHTMLAttributes } from "react";

type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "sm" | "md" | "icon";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
}

const VARIANT_CLASSES: Record<Variant, string> = {
  primary:
    "bg-[var(--accent)] text-[var(--accent-fg)] border border-transparent hover:bg-[var(--accent-hover)] disabled:opacity-45",
  secondary:
    "bg-[var(--surface)] text-[var(--ink)] border border-[var(--border)] hover:bg-[var(--hover)] hover:border-[var(--border-strong)] disabled:opacity-45",
  ghost:
    "bg-transparent text-[var(--ink-secondary)] border border-transparent hover:bg-[var(--hover)] hover:text-[var(--ink)] disabled:opacity-45",
  danger:
    "bg-[var(--status-error-bg)] text-[var(--status-error)] border border-[var(--status-error-border)] hover:brightness-95 disabled:opacity-45",
};

const SIZE_CLASSES: Record<Size, string> = {
  sm: "h-7 px-2.5 text-[12.5px] gap-1.5 rounded-[5px]",
  md: "h-8 px-3 text-[13px] gap-1.5 rounded-[6px]",
  icon: "h-7 w-7 p-0 rounded-[5px]",
};

export function Button({
  variant = "secondary",
  size = "md",
  className = "",
  type = "button",
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={`inline-flex items-center justify-center font-medium leading-none transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] cursor-pointer disabled:cursor-not-allowed ${VARIANT_CLASSES[variant]} ${SIZE_CLASSES[size]} ${className}`}
      {...props}
    />
  );
}
