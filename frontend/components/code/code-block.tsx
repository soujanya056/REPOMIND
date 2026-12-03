import { Fragment, useMemo } from "react";
import { CopyButton } from "@/components/ui/copy-button";
import { highlightLines } from "@/lib/highlight";
import { languageName } from "@/lib/format";

/** Highlighted source with optional line numbers. */
export function CodeLines({
  code,
  language,
  startLine,
  maxLines,
  className = "",
}: {
  code: string;
  language?: string | null;
  /** Show line numbers beginning at this line. */
  startLine?: number;
  maxLines?: number;
  className?: string;
}) {
  const lines = useMemo(() => highlightLines(code, language), [code, language]);
  const visible = maxLines ? lines.slice(0, maxLines) : lines;
  const gutter = startLine === undefined ? 0 : String(startLine + visible.length).length;

  return (
    <pre
      tabIndex={0}
      className={`overflow-auto bg-canvas py-3 font-mono text-[12.5px] leading-5 text-ink ${className}`}
    >
      <code className="block w-max min-w-full">
        {visible.map((tokens, index) => (
          <span key={index} className="flex px-4">
            {startLine !== undefined && (
              <span
                aria-hidden="true"
                className="mr-4 shrink-0 select-none text-right text-muted/70"
                style={{ width: `${gutter}ch` }}
              >
                {startLine + index}
              </span>
            )}
            <span className="whitespace-pre">
              {tokens.length === 0
                ? " "
                : tokens.map((token, position) =>
                    token.kind === "plain" ? (
                      <Fragment key={position}>{token.text}</Fragment>
                    ) : (
                      <span key={position} className={`tok-${token.kind}`}>
                        {token.text}
                      </span>
                    ),
                  )}
            </span>
          </span>
        ))}
      </code>
    </pre>
  );
}

/** A fenced code block with a language label and a copy button. */
export function CodeBlock({ code, language }: { code: string; language?: string }) {
  return (
    <figure className="overflow-hidden rounded-lg border border-line">
      <figcaption className="flex items-center justify-between border-b border-line bg-surface py-1 pl-4 pr-2">
        <span className="font-mono text-xs text-muted">{language ? languageName(language.toLowerCase()) : "Code"}</span>
        <CopyButton text={code} label="Copy code" />
      </figcaption>
      <CodeLines code={code} language={language} className="max-h-96" />
    </figure>
  );
}
