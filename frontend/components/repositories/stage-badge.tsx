import { CircleCheckIcon, CircleDashedIcon, CircleDotIcon, InfoIcon, type Icon } from "@/components/icons";
import { Badge } from "@/components/ui/feedback";
import { indexStage, STAGE_LABEL, type IndexStage } from "@/lib/repositories";
import type { Repository } from "@/lib/types";

const STYLES: Record<IndexStage, { tone: "neutral" | "primary" | "accent" | "warn"; icon: Icon }> = {
  empty: { tone: "neutral", icon: CircleDashedIcon },
  unsupported: { tone: "neutral", icon: InfoIcon },
  imported: { tone: "neutral", icon: CircleDashedIcon },
  parsed: { tone: "accent", icon: CircleDotIcon },
  partial: { tone: "warn", icon: CircleDotIcon },
  ready: { tone: "primary", icon: CircleCheckIcon },
};

export function StageBadge({ repository }: { repository: Repository }) {
  const stage = indexStage(repository);
  return (
    <Badge tone={STYLES[stage].tone} icon={STYLES[stage].icon}>
      {STAGE_LABEL[stage]}
    </Badge>
  );
}
