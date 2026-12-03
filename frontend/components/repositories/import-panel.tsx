"use client";

import { useState } from "react";
import { BracesIcon, DownloadIcon, FolderGit2Icon, GitBranchIcon } from "@/components/icons";
import { Button, Spinner } from "@/components/ui/button";
import { Alert, Badge } from "@/components/ui/feedback";
import { Input } from "@/components/ui/form";
import { Section } from "@/components/ui/layout";
import { formatNumber, languageName } from "@/lib/format";
import { indexStage, setupNotice } from "@/lib/repositories";
import { useWorkspace } from "@/providers/workspace-provider";

const SAMPLE_REPOSITORIES = [
  { name: "octocat/Spoon-Knife", note: "quick test", url: "https://github.com/octocat/Spoon-Knife", branch: "main" },
  { name: "fastapi/fastapi", url: "https://github.com/fastapi/fastapi", branch: "master" },
  { name: "pallets/flask", url: "https://github.com/pallets/flask", branch: "main" },
  { name: "psf/requests", url: "https://github.com/psf/requests", branch: "main" },
];

export function ImportPanel() {
  const { importState, importRepository, repositories, operations, parseRepository } = useWorkspace();
  const [url, setUrl] = useState("");
  const [branch, setBranch] = useState("main");
  const { running, result, error } = importState;
  const imported = result ? repositories.find((repository) => repository.id === result.repository.id) : undefined;
  const importedBusy = imported ? operations[imported.id]?.running : undefined;
  const importedStage = imported ? indexStage(imported) : null;
  // An import can succeed and still leave nothing that can be parsed.
  const blocked = imported && (importedStage === "empty" || importedStage === "unsupported") ? setupNotice(imported) : null;

  return (
    <div id="import" className="scroll-mt-20">
      <Section
        title="Import a GitHub repository"
        description="Public repositories only. RepoMind makes a shallow clone and catalogs the source files."
      >
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (url.trim()) void importRepository(url, branch);
          }}
        >
          <div className="flex flex-col gap-3 md:flex-row">
            <Input
              className="flex-1"
              icon={FolderGit2Icon}
              type="url"
              required
              aria-label="GitHub repository URL"
              placeholder="https://github.com/owner/repository"
              value={url}
              onChange={(event) => setUrl(event.target.value)}
            />
            <Input
              className="md:w-44"
              icon={GitBranchIcon}
              type="text"
              aria-label="Branch"
              placeholder="main"
              value={branch}
              onChange={(event) => setBranch(event.target.value)}
            />
            <Button type="submit" icon={DownloadIcon} loading={running}>
              {running ? "Importing…" : "Import repository"}
            </Button>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-muted">Try a sample:</span>
            {SAMPLE_REPOSITORIES.map((sample) => (
              <button
                key={sample.url}
                type="button"
                onClick={() => {
                  setUrl(sample.url);
                  setBranch(sample.branch);
                }}
                className="rounded-md border border-line bg-surface px-2.5 py-1 font-mono text-xs text-ink-soft hover:border-primary-line hover:bg-primary-soft hover:text-primary-hover"
              >
                {sample.name}
                {sample.note && <span className="ml-1 font-sans text-muted">({sample.note})</span>}
              </button>
            ))}
          </div>
        </form>

        {running && (
          <div role="status" className="mt-4 flex gap-3 rounded-lg border border-primary-line bg-primary-soft p-4">
            <Spinner className="mt-0.5 size-4 text-primary" />
            <div className="text-sm">
              <p className="font-medium text-ink">Cloning repository from GitHub…</p>
              <p className="text-[13px] text-ink-soft">Making a shallow single-branch clone and cataloging source files.</p>
            </div>
          </div>
        )}

        {error && (
          <Alert tone="error" title="Import failed" className="mt-4">
            {error}
          </Alert>
        )}

        {result && (
          <Alert
            tone={importedStage === "empty" ? "warning" : "success"}
            title={result.message}
            className="mt-4"
            action={
              imported && (importedStage === "imported" || importedBusy) ? (
                <Button
                  size="sm"
                  icon={BracesIcon}
                  loading={importedBusy === "parse"}
                  onClick={() => void parseRepository(imported.id)}
                >
                  {importedBusy === "parse" ? "Parsing…" : "Parse code next"}
                </Button>
              ) : undefined
            }
          >
            <p>
              <a
                href={result.repository.github_url}
                target="_blank"
                rel="noreferrer"
                className="font-medium text-primary underline underline-offset-2"
              >
                {result.repository.owner}/{result.repository.name}
              </a>
              {" · "}branch <span className="font-mono">{result.repository.default_branch}</span>
              {" · "}
              {formatNumber(result.files_imported)} files discovered · ID #{result.repository.id}
            </p>
            {blocked && (
              <p className="mt-2">
                <span className="font-medium text-ink">{blocked.title}.</span> {blocked.detail}
              </p>
            )}
            {Object.keys(result.languages).length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {Object.entries(result.languages)
                  .sort((a, b) => b[1] - a[1])
                  .map(([language, count]) => (
                    <Badge key={language}>
                      {languageName(language)} <span className="text-muted">{count}</span>
                    </Badge>
                  ))}
              </div>
            )}
          </Alert>
        )}
      </Section>
    </div>
  );
}
