import type { Metadata } from "next";
import "./globals.css";
import { Providers } from "./providers";

export const metadata: Metadata = {
  title: {
    default: "RepoMind – AI-Powered GitHub Repository Intelligence",
    template: "%s · RepoMind",
  },
  description:
    "Analyze GitHub codebases, perform semantic code search, and ask questions using Retrieval-Augmented Generation (RAG).",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="antialiased">
      <body>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
