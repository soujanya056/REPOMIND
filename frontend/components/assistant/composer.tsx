"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { ArrowUpIcon, SquareIcon } from "@/components/icons";
import { Button } from "@/components/ui/button";

/** The backend rejects longer questions. */
const MAX_LENGTH = 2000;

export function Composer({
  disabled,
  streaming,
  placeholder,
  onSend,
  onStop,
}: {
  disabled: boolean;
  streaming: boolean;
  placeholder: string;
  onSend: (question: string) => void;
  onStop: () => void;
}) {
  const [value, setValue] = useState("");
  const textarea = useRef<HTMLTextAreaElement>(null);
  const canSend = !disabled && !streaming && value.trim().length > 0;

  useLayoutEffect(() => {
    const element = textarea.current;
    if (!element) return;
    element.style.height = "auto";
    if (element.scrollHeight) element.style.height = `${Math.min(element.scrollHeight, 192)}px`;
  }, [value]);

  const submit = () => {
    if (!canSend) return;
    onSend(value);
    setValue("");
  };

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <div className="flex items-end gap-2 rounded-xl border border-line-strong bg-surface p-2 shadow-card focus-within:border-primary focus-within:ring-2 focus-within:ring-primary-line">
        <textarea
          ref={textarea}
          rows={1}
          value={value}
          maxLength={MAX_LENGTH}
          disabled={disabled}
          aria-label="Your question about the repository"
          placeholder={placeholder}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              submit();
            }
          }}
          className="max-h-48 min-h-10 flex-1 resize-none bg-transparent px-2 py-2 text-sm leading-6 text-ink outline-none placeholder:text-muted disabled:cursor-not-allowed"
        />
        {streaming ? (
          <Button variant="secondary" icon={SquareIcon} onClick={onStop}>
            Stop
          </Button>
        ) : (
          <Button type="submit" icon={ArrowUpIcon} disabled={!canSend}>
            Ask
          </Button>
        )}
      </div>
      <p className="mt-1.5 flex justify-between gap-3 px-1 text-[11px] text-muted">
        <span>Enter to send · Shift + Enter for a new line. Check answers against the cited code.</span>
        {value.length > MAX_LENGTH * 0.8 && (
          <span className="tabular-nums">
            {value.length}/{MAX_LENGTH}
          </span>
        )}
      </p>
    </form>
  );
}
