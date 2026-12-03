/**
 * A small dependency-free syntax highlighter. It recognises comments, strings,
 * numbers, keywords, calls and type names, which is enough for snippet reading.
 */

export type TokenKind = "plain" | "comment" | "string" | "number" | "keyword" | "function" | "type";

export interface Token {
  kind: TokenKind;
  text: string;
}

type Family = "clike" | "python" | "hash" | "markup" | "sql" | "css" | "none";

const words = (list: string) => new Set(list.split(" "));

const KEYWORDS: Record<Family, Set<string>> = {
  clike: words(
    "abstract any as async await boolean break case catch chan class const constructor continue crate declare default defer delete do double dyn else enum export extends extern false final finally float fn for from func function get go if impl implements import in instanceof int interface keyof let long loop match mod mut namespace new nil null number of package private protected pub public readonly return select self set static string struct super switch this throw throws trait true try type typeof undefined unsafe use val var void where while with yield",
  ),
  python: words(
    "False None True and as assert async await break case class continue def del elif else except finally for from global if import in is lambda match nonlocal not or pass raise return self try while with yield",
  ),
  hash: words(
    "begin break case class def do done echo elif else end esac export false fi for function if in local module next nil return then true until when while yield",
  ),
  markup: words(""),
  sql: words(
    "add alter and as asc between by case create delete desc distinct drop else end exists from group having in index inner insert into is join key left like limit not null offset on or order outer primary references right select set table then union unique update values view when where with",
  ),
  css: words("important media supports keyframes import"),
  none: words(""),
};

const LANGUAGE_FAMILY: Record<string, Family> = {
  python: "python",
  py: "python",
  javascript: "clike",
  js: "clike",
  jsx: "clike",
  typescript: "clike",
  ts: "clike",
  tsx: "clike",
  json: "clike",
  go: "clike",
  rust: "clike",
  java: "clike",
  c: "clike",
  cpp: "clike",
  csharp: "clike",
  swift: "clike",
  kotlin: "clike",
  scala: "clike",
  dart: "clike",
  php: "clike",
  zig: "clike",
  shell: "hash",
  bash: "hash",
  sh: "hash",
  powershell: "hash",
  yaml: "hash",
  yml: "hash",
  toml: "hash",
  ruby: "hash",
  r: "hash",
  dockerfile: "hash",
  makefile: "hash",
  html: "markup",
  xml: "markup",
  sql: "sql",
  lua: "sql",
  css: "css",
  scss: "css",
  less: "css",
};

const DOUBLE = String.raw`"(?:\\.|[^"\\\n])*"?`;
const SINGLE = String.raw`'(?:\\.|[^'\\\n])*'?`;
const BLOCK_COMMENT = String.raw`\/\*[\s\S]*?(?:\*\/|$)`;

const COMMENT: Record<Family, string | null> = {
  clike: String.raw`\/\/[^\n]*|${BLOCK_COMMENT}`,
  python: String.raw`#[^\n]*`,
  hash: String.raw`#[^\n]*`,
  markup: String.raw`<!--[\s\S]*?(?:-->|$)`,
  sql: String.raw`--[^\n]*|${BLOCK_COMMENT}`,
  css: BLOCK_COMMENT,
  none: null,
};

const STRING: Record<Family, string | null> = {
  clike: `${DOUBLE}|${SINGLE}|\`(?:\\\\.|[^\`\\\\])*\`?`,
  python: `"""[\\s\\S]*?(?:"""|$)|'''[\\s\\S]*?(?:'''|$)|${DOUBLE}|${SINGLE}`,
  hash: `${DOUBLE}|${SINGLE}`,
  markup: `${DOUBLE}|${SINGLE}`,
  sql: `${DOUBLE}|${SINGLE}`,
  css: `${DOUBLE}|${SINGLE}`,
  none: null,
};

function tokenize(code: string, family: Family): Token[] {
  if (family === "none") return [{ kind: "plain", text: code }];

  const parts = [
    `(?<comment>${COMMENT[family]})`,
    `(?<string>${STRING[family]})`,
    String.raw`(?<number>\b(?:0[xX][\da-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b)`,
    String.raw`(?<word>[A-Za-z_$][\w$]*)`,
  ];
  if (family === "markup") parts.splice(2, 0, String.raw`(?<tag><\/?[A-Za-z][\w:.-]*|\/?>)`);

  const pattern = new RegExp(parts.join("|"), "g");
  const tokens: Token[] = [];
  let cursor = 0;

  for (let match = pattern.exec(code); match; match = pattern.exec(code)) {
    const groups = match.groups ?? {};
    const text = match[0];
    let kind: TokenKind = "plain";

    if (groups.comment !== undefined) kind = "comment";
    else if (groups.string !== undefined) kind = "string";
    else if (groups.tag !== undefined) kind = "keyword";
    else if (family === "markup") kind = "plain";
    else if (groups.number !== undefined) kind = "number";
    else if (KEYWORDS[family].has(family === "sql" ? text.toLowerCase() : text)) kind = "keyword";
    else if (/^\s*\(/.test(code.slice(pattern.lastIndex, pattern.lastIndex + 8))) kind = "function";
    else if (/^[A-Z][a-z0-9]+[\w$]*$/.test(text)) kind = "type";

    if (match.index > cursor) tokens.push({ kind: "plain", text: code.slice(cursor, match.index) });
    tokens.push({ kind, text });
    cursor = pattern.lastIndex;
  }
  if (cursor < code.length) tokens.push({ kind: "plain", text: code.slice(cursor) });
  return tokens;
}

/** Tokens grouped by source line, so code can be rendered with line numbers. */
export function highlightLines(code: string, language: string | null | undefined): Token[][] {
  const family = LANGUAGE_FAMILY[(language ?? "").toLowerCase()] ?? "none";
  const lines: Token[][] = [[]];
  for (const token of tokenize(code.replace(/\r\n?/g, "\n"), family)) {
    token.text.split("\n").forEach((text, index) => {
      if (index > 0) lines.push([]);
      if (text) lines[lines.length - 1].push({ kind: token.kind, text });
    });
  }
  return lines;
}
