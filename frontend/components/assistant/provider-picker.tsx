"use client";

import { CircleCheckIcon, CircleDashedIcon, TriangleAlertIcon } from "@/components/icons";
import { useChat } from "@/providers/chat-provider";
import { useWorkspace } from "@/providers/workspace-provider";

const PROVIDERS = ["gemini", "openai", "ollama"];
export const PROVIDER_NAMES: Record<string, string> = { gemini: "Gemini", openai: "OpenAI", ollama: "Ollama" };

export function ProviderPicker() {
  const { providers } = useWorkspace();
  const { provider, setProvider } = useChat();

  return (
    <div role="group" aria-label="LLM provider" className="inline-flex rounded-lg border border-line bg-subtle p-0.5">
      {PROVIDERS.map((key) => {
        const info = providers.find((item) => item.provider === key);
        const available = info?.is_available ?? false;
        const selected = provider === key;
        const StatusIcon = available ? CircleCheckIcon : info?.configured ? TriangleAlertIcon : CircleDashedIcon;
        const status = !info ? "status unknown" : available ? "available" : info.configured ? "unavailable" : "not set up";

        return (
          <button
            key={key}
            type="button"
            aria-pressed={selected}
            disabled={providers.length > 0 && !available}
            onClick={() => setProvider(key)}
            title={
              available
                ? `${PROVIDER_NAMES[key]}: ${info?.model}`
                : `${PROVIDER_NAMES[key]} is ${status}${info?.error ? `: ${info.error}` : ". Configure it in backend/.env"}`
            }
            className={`inline-flex h-8 items-center gap-1.5 rounded-md px-2.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:text-muted ${
              selected ? "bg-surface text-primary-hover shadow-card" : "text-ink-soft enabled:hover:text-ink"
            }`}
          >
            <StatusIcon className={`size-3.5 ${selected && available ? "text-primary" : "text-muted"}`} />
            {PROVIDER_NAMES[key]}
            <span className="sr-only">({status})</span>
          </button>
        );
      })}
    </div>
  );
}
