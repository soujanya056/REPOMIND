// Repository states and Dashboard calculations.
// Run with: npm test (needs Node 22.6 or later, which can load TypeScript directly).
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  activeEmbeddings,
  dashboardTotals,
  fileProgress,
  indexStage,
  isParseable,
  isSearchable,
  resolveRepositoryId,
  setupNotice,
  STAGE_LABEL,
} from "../lib/repositories.ts";
import { apiPathUrl } from "../lib/api.ts";

const repo = (overrides = {}) => ({
  id: 1,
  owner: "acme",
  name: "widgets",
  status: "completed",
  file_count: 0,
  files_supported: 0,
  files_parsed: 0,
  files_indexed: 0,
  chunk_count: 0,
  embedding_count: 0,
  active_embedding_count: 0,
  ...overrides,
});

const counts = (discovered, supported, parsed, indexed, chunks) => ({
  file_count: discovered,
  files_supported: supported,
  files_parsed: parsed,
  files_indexed: indexed,
  chunk_count: chunks,
  embedding_count: chunks,
  active_embedding_count: chunks,
});

const FOUR = [
  repo({ id: 1, name: "Spoon-Knife", ...counts(3, 0, 0, 0, 0) }),
  repo({ id: 2, name: "Ransomware-Simulation", status: "indexed", ...counts(7, 2, 2, 2, 15) }),
  repo({ id: 3, name: "macroeconomic-forecasting-ml", ...counts(2, 0, 0, 0, 0) }),
  repo({ id: 4, name: "ScholarPath-AI", status: "indexed", ...counts(28, 23, 23, 23, 85) }),
];

describe("dashboard calculations", () => {
  it("totals the four repositories", () => {
    assert.deepEqual(dashboardTotals(FOUR), {
      repositories: 4,
      discoveredFiles: 40,
      supportedFiles: 25,
      parsedFiles: 25,
      indexedFiles: 25,
      chunks: 100,
      activeEmbeddings: 100,
      otherModelEmbeddings: 0,
    });
  });

  it("separates embeddings from other models", () => {
    const totals = dashboardTotals([repo({ chunk_count: 4, embedding_count: 6, active_embedding_count: 2 })]);
    assert.equal(totals.activeEmbeddings, 2);
    assert.equal(totals.otherModelEmbeddings, 4);
  });

  it("reports unavailable figures as null, not zero", () => {
    const old = repo({ file_count: 3, chunk_count: 2, embedding_count: 2 });
    delete old.files_supported;
    old.files_parsed = null;
    delete old.files_indexed;
    delete old.active_embedding_count;
    const totals = dashboardTotals([FOUR[1], old]);
    assert.equal(totals.discoveredFiles, 10);
    assert.equal(totals.supportedFiles, null);
    assert.equal(totals.parsedFiles, null);
    assert.equal(totals.indexedFiles, null);
    assert.equal(totals.activeEmbeddings, null);
    assert.equal(totals.otherModelEmbeddings, null);
  });

  it("handles no repositories", () => {
    assert.equal(dashboardTotals([]).discoveredFiles, 0);
    assert.equal(dashboardTotals([]).activeEmbeddings, 0);
  });
});

describe("repository states", () => {
  it("classifies the four repositories", () => {
    assert.deepEqual(FOUR.map(indexStage), ["unsupported", "ready", "unsupported", "ready"]);
    assert.equal(STAGE_LABEL.unsupported, "No supported files");
    assert.deepEqual(FOUR.map(isSearchable), [false, true, false, true]);
    assert.deepEqual(FOUR.map(isParseable), [false, true, false, true]);
  });

  it("ignores the stored status", () => {
    const stale = repo({ status: "indexed", file_count: 2, files_supported: 2, chunk_count: 3 });
    assert.equal(indexStage(stale), "parsed");
    assert.equal(isSearchable(stale), false);
    assert.equal(indexStage({ ...stale, status: "completed", embedding_count: 3, active_embedding_count: 3 }), "ready");
  });

  it("walks through empty, needs parsing, needs embeddings, partial and ready", () => {
    const files = { file_count: 2, files_supported: 2 };
    assert.equal(indexStage(repo()), "empty");
    assert.equal(indexStage(repo(files)), "imported");
    assert.equal(indexStage(repo({ ...files, chunk_count: 4 })), "parsed");
    assert.equal(indexStage(repo({ ...files, chunk_count: 4, active_embedding_count: 1 })), "partial");
    assert.equal(indexStage(repo({ ...files, chunk_count: 4, active_embedding_count: 4 })), "ready");
  });

  it("does not treat other-model embeddings as searchable", () => {
    const other = repo({ file_count: 1, files_supported: 1, chunk_count: 2, embedding_count: 2 });
    assert.equal(activeEmbeddings(other), 0);
    assert.equal(indexStage(other), "parsed");
    assert.equal(isSearchable(other), false);
    assert.equal(setupNotice(other).title, "No embeddings for the active model");
  });

  it("does not claim 'no supported files' when the count is unknown", () => {
    const unknown = repo({ file_count: 3, files_supported: null });
    assert.equal(indexStage(unknown), "imported");
  });

  it("explains why a repository cannot be searched", () => {
    assert.match(setupNotice(FOUR[0]).detail, /None of the 3 discovered files/);
    assert.match(setupNotice(FOUR[0]).detail, /parsing, embedding, Search and Ask AI are unavailable/);
    assert.match(setupNotice(repo({ file_count: 1 })).detail, /The only discovered file/);
    assert.match(setupNotice(repo({ file_count: 1, files_supported: 1 })).detail, /Parse the code/);
    assert.equal(setupNotice(repo()).title, "No files were discovered");
    assert.equal(setupNotice(FOUR[1]), null);
  });

  it("describes file progress", () => {
    assert.equal(fileProgress(FOUR[3]), "23 supported · 23 parsed · 23 indexed");
    assert.equal(
      fileProgress(repo({ file_count: 5, files_supported: 4, files_parsed: 3, files_indexed: 1, chunk_count: 6 })),
      "3 of 4 supported files produced chunks · 1 indexed",
    );
    assert.equal(fileProgress(repo({ files_parsed: null })), null);
  });

  it("selects a searchable repository by default and keeps a valid choice", () => {
    assert.equal(resolveRepositoryId(FOUR, null), 2);
    assert.equal(resolveRepositoryId(FOUR, 3), 3);
    assert.equal(resolveRepositoryId([], null), null);
  });
});

describe("api url normalization", () => {
  it("prevents duplicate slashes between base URL and path", () => {
    assert.doesNotMatch(apiPathUrl("/api/health"), /[^:]\/\//);
    assert.doesNotMatch(apiPathUrl("api/health"), /[^:]\/\//);
    assert.match(apiPathUrl("api/health"), /\/api\/health$/);
  });
});
