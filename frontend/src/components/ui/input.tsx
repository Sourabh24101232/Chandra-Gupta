import type { InputHTMLAttributes, Ref, TextareaHTMLAttributes } from "react";

export function Input({
  className = "",
  ref,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { ref?: Ref<HTMLInputElement> }) {
  return (
    <input
      ref={ref}
      className={`h-8 w-full rounded-[5px] border border-[var(--border)] bg-[var(--surface)] px-2.5 text-[13px] text-[var(--ink)] placeholder:text-[var(--ink-muted)] transition-colors duration-150 focus:border-[var(--accent)] focus:outline-none disabled:opacity-50 ${className}`}
      {...props}
    />
  );
}

export function Textarea({
  className = "",
  ref,
  ...props
}: TextareaHTMLAttributes<HTMLTextAreaElement> & {
  ref?: Ref<HTMLTextAreaElement>;
}) {
  return (
    <textarea
      ref={ref}
      className={`w-full resize-none bg-transparent text-[14.5px] leading-[1.6] text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:outline-none disabled:opacity-50 ${className}`}
      {...props}
    />
  );
}
