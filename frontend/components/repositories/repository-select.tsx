"use client";

import { Select } from "@/components/ui/form";
import { fullName, indexStage, STAGE_LABEL } from "@/lib/repositories";
import { useWorkspace } from "@/providers/workspace-provider";

export function RepositorySelect({
  value,
  onChange,
  label,
  className = "",
}: {
  value: number | null;
  onChange: (id: number) => void;
  label: string;
  className?: string;
}) {
  const { repositories, repositoriesStatus } = useWorkspace();

  return (
    <Select
      className={className}
      aria-label={label}
      value={value ?? ""}
      disabled={repositories.length === 0}
      onChange={(event) => onChange(Number(event.target.value))}
    >
      {repositories.length === 0 ? (
        <option value="">{repositoriesStatus === "loading" ? "Loading repositories…" : "No repositories"}</option>
      ) : (
        repositories.map((repository) => {
          const stage = indexStage(repository);
          return (
            <option key={repository.id} value={repository.id}>
              {fullName(repository)}
              {stage === "ready" ? "" : ` (${STAGE_LABEL[stage].toLowerCase()})`}
            </option>
          );
        })
      )}
    </Select>
  );
}
