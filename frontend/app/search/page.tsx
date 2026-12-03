import type { Metadata } from "next";
import { SearchView } from "@/components/search/search-view";

export const metadata: Metadata = { title: "Semantic Search" };

export default function Page() {
  return <SearchView />;
}
