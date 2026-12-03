import type { Metadata } from "next";
import { RepositoriesView } from "@/components/repositories/repositories-view";

export const metadata: Metadata = { title: "Repositories" };

export default function Page() {
  return <RepositoriesView />;
}
