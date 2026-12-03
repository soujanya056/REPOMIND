/**
 * A compact Markdown renderer for assistant answers. It builds React elements
 * only (no raw HTML injection), so model output cannot inject markup.
 */
import { Fragment } from "react";
import { CodeBlock } from "@/components/code/code-block";

interface Citations {
  /** Number of sources attached to the answer; [n] is linked when 1 <= n <= count. */
  count: number;
  onCite: (index: number) => void;
}

const FENCE = /^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*)/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
const LIST_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const QUOTE = /^\s{0,3}>\s?(.*)$/;
const TABLE_DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

const INLINE =
  /(`+)([\s\S]*?[^`])\1(?!`)|\*\*(?=\S)([\s\S]*?\S)\*\*|(?<![\w*])\*(?=[^\s*])([^*]*?[^\s*])\*(?!\w)|(?<!\w)_(?=[^\s_])([^_]*?[^\s_])_(?!\w)|\[([^\]\n]+)\]\(([^()\s]+(?:\([^()\s]*\))?[^()\s]*)\)|\[(\d+(?:\s*,\s*\d+)*)\]/g;

function renderInline(text: string, citations: Citations): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  let cursor = 0;

  for (const match of text.matchAll(INLINE)) {
    const [whole, tick, code, bold, star, underscore, linkText, href, cited] = match;
    const key = match.index;
    if (match.index > cursor) nodes.push(text.slice(cursor, match.index));
    cursor = match.index + whole.length;

    if (tick) {
      nodes.push(
        <code key={key} className="break-words rounded border border-line bg-canvas px-1 py-px font-mono text-[0.86em]">
          {code}
        </code>,
      );
    } else if (bold) {
      nodes.push(
        <strong key={key} className="font-semibold text-ink">
          {renderInline(bold, citations)}
        </strong>,
      );
    } else if (star || underscore) {
      nodes.push(<em key={key}>{renderInline(star || underscore, citations)}</em>);
    } else if (linkText) {
      nodes.push(
        /^(https?:|mailto:)/i.test(href) ? (
          <a
            key={key}
            href={href}
            target="_blank"
            rel="noreferrer"
            className="text-primary underline underline-offset-2 hover:text-primary-hover"
          >
            {renderInline(linkText, citations)}
          </a>
        ) : (
          <Fragment key={key}>{renderInline(linkText, citations)}</Fragment>
        ),
      );
    } else {
      const numbers = cited.split(",").map((value) => Number(value.trim()));
      if (numbers.every((value) => value >= 1 && value <= citations.count)) {
        nodes.push(
          <Fragment key={key}>
            {numbers.map((value) => (
              <button
                key={value}
                type="button"
                onClick={() => citations.onCite(value - 1)}
                aria-label={`Open source ${value}`}
                className="mx-0.5 inline-flex h-[1.35em] min-w-[1.35em] items-center justify-center rounded border border-primary-line bg-primary-soft px-1 align-[0.05em] font-mono text-[0.75em] font-semibold text-primary-hover hover:bg-primary hover:text-white"
              >
                {value}
              </button>
            ))}
          </Fragment>,
        );
      } else {
        nodes.push(whole);
      }
    }
  }

  if (cursor < text.length) nodes.push(text.slice(cursor));
  return nodes;
}

const splitRow = (line: string) =>
  line
    .trim()
    .replace(/^\||\|$/g, "")
    .split(/(?<!\\)\|/)
    .map((cell) => cell.trim().replace(/\\\|/g, "|"));

const indentOf = (line: string) => line.length - line.trimStart().length;

const startsBlock = (line: string, next: string | undefined) =>
  FENCE.test(line) ||
  HEADING.test(line) ||
  RULE.test(line) ||
  QUOTE.test(line) ||
  LIST_ITEM.test(line) ||
  (line.includes("|") && next !== undefined && next.includes("-") && TABLE_DIVIDER.test(next));

function renderBlocks(lines: string[], citations: Citations, tight = false): React.ReactNode[] {
  const blocks: React.ReactNode[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    const key = index;

    if (!line.trim()) {
      index += 1;
      continue;
    }

    const fence = line.match(FENCE);
    if (fence) {
      const [, indent, marker, language] = fence;
      const body: string[] = [];
      index += 1;
      // An unclosed fence (still streaming) simply runs to the end.
      while (index < lines.length && !lines[index].trim().startsWith(marker)) {
        body.push(lines[index].slice(Math.min(indent.length, indentOf(lines[index]))));
        index += 1;
      }
      index += 1;
      blocks.push(<CodeBlock key={key} code={body.join("\n")} language={language || undefined} />);
      continue;
    }

    const heading = line.match(HEADING);
    if (heading) {
      const level = heading[1].length;
      const Tag = level <= 2 ? "h3" : "h4";
      blocks.push(
        <Tag key={key} className={`pt-1 font-semibold text-ink ${level <= 2 ? "text-base" : "text-sm"}`}>
          {renderInline(heading[2], citations)}
        </Tag>,
      );
      index += 1;
      continue;
    }

    if (RULE.test(line)) {
      blocks.push(<hr key={key} className="border-line" />);
      index += 1;
      continue;
    }

    if (QUOTE.test(line)) {
      const body: string[] = [];
      while (index < lines.length && QUOTE.test(lines[index])) {
        body.push(lines[index].match(QUOTE)![1]);
        index += 1;
      }
      blocks.push(
        <blockquote key={key} className="space-y-2 border-l-2 border-primary-line pl-3 text-ink-soft">
          {renderBlocks(body, citations)}
        </blockquote>,
      );
      continue;
    }

    const next = lines[index + 1];
    if (line.includes("|") && next !== undefined && next.includes("-") && TABLE_DIVIDER.test(next)) {
      const header = splitRow(line);
      const rows: string[][] = [];
      index += 2;
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        rows.push(splitRow(lines[index]));
        index += 1;
      }
      blocks.push(
        <div key={key} className="overflow-x-auto rounded-lg border border-line">
          <table className="w-full text-left text-[13px]">
            <thead className="bg-canvas">
              <tr>
                {header.map((cell, column) => (
                  <th key={column} className="border-b border-line px-3 py-2 font-semibold">
                    {renderInline(cell, citations)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex} className="border-b border-line last:border-0">
                  {header.map((_, column) => (
                    <td key={column} className="px-3 py-2 align-top">
                      {renderInline(row[column] ?? "", citations)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    const first = line.match(LIST_ITEM);
    if (first) {
      const baseIndent = first[1].length;
      const ordered = /\d/.test(first[2]);
      const items: string[][] = [];

      while (index < lines.length) {
        const current = lines[index];
        const item = current.match(LIST_ITEM);
        if (item && item[1].length <= baseIndent + 1) {
          if (/\d/.test(item[2]) !== ordered) break;
          items.push([item[3]]);
        } else if (!current.trim()) {
          // A blank line continues the list only if more list content follows.
          const following = lines.slice(index + 1).find((candidate) => candidate.trim());
          if (!following) break;
          const sibling = following.match(LIST_ITEM);
          if (indentOf(following) <= baseIndent && !(sibling && /\d/.test(sibling[2]) === ordered)) break;
          items[items.length - 1].push("");
        } else if (indentOf(current) > baseIndent) {
          items[items.length - 1].push(current.slice(Math.min(indentOf(current), baseIndent + 2)));
        } else if (!startsBlock(current, lines[index + 1])) {
          items[items.length - 1].push(current);
        } else {
          break;
        }
        index += 1;
      }

      const List = ordered ? "ol" : "ul";
      blocks.push(
        <List
          key={key}
          start={ordered ? parseInt(first[2], 10) : undefined}
          className={`space-y-1.5 pl-5 marker:text-muted ${ordered ? "list-decimal" : "list-disc"}`}
        >
          {items.map((item, position) => (
            <li key={position} className="space-y-2 pl-0.5">
              {renderBlocks(item, citations, true)}
            </li>
          ))}
        </List>,
      );
      continue;
    }

    const paragraph = [line];
    index += 1;
    while (index < lines.length && lines[index].trim() && !startsBlock(lines[index], lines[index + 1])) {
      paragraph.push(lines[index]);
      index += 1;
    }
    const content = renderInline(paragraph.map((part) => part.trim()).join("\n"), citations);
    blocks.push(
      tight ? (
        <div key={key} className="whitespace-pre-line">
          {content}
        </div>
      ) : (
        <p key={key} className="whitespace-pre-line">
          {content}
        </p>
      ),
    );
  }

  return blocks;
}

export function Markdown({ content, citationCount, onCite }: { content: string; citationCount: number; onCite: (index: number) => void }) {
  return (
    <div className="space-y-3 break-words text-sm leading-6 text-ink-soft">
      {renderBlocks(content.replace(/\r\n?/g, "\n").split("\n"), { count: citationCount, onCite })}
    </div>
  );
}
