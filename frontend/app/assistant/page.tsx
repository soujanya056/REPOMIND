import type { Metadata } from "next";
import { AssistantView } from "@/components/assistant/assistant-view";

export const metadata: Metadata = { title: "Ask AI" };

export default function Page() {
  return <AssistantView />;
}
