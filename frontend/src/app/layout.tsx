import type { Metadata } from "next";
import Link from "next/link";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Provenance: grounded FOIA review",
  description:
    "A FOIA review agent where the LLM proposes and code decides: every claim is checked against its source before a person approves the letter.",
};

const nav = [
  { href: "/", label: "Requests" },
  { href: "/results", label: "Evaluation" },
  { href: "/about", label: "How it works" },
];

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col bg-stone-50 text-stone-900">
        <header className="border-b border-stone-200 bg-white">
          <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
            <Link href="/" className="flex items-baseline gap-3">
              <span className="text-lg font-semibold tracking-tight">Provenance</span>
              <span className="hidden text-sm text-stone-500 sm:inline">grounded FOIA review</span>
            </Link>
            <nav className="flex gap-5 text-sm">
              {nav.map((n) => (
                <Link key={n.href} href={n.href} className="text-stone-600 hover:text-stone-900">
                  {n.label}
                </Link>
              ))}
            </nav>
          </div>
        </header>
        <main className="mx-auto w-full max-w-6xl flex-1 px-6 py-8">{children}</main>
        <footer className="border-t border-stone-200 bg-white">
          <div className="mx-auto max-w-6xl px-6 py-4 text-xs text-stone-500">
            The Federal Product Safety Bureau (FPSB) is a fictional agency used to test this system. Letters
            are drafts for human review, not legal advice.
          </div>
        </footer>
      </body>
    </html>
  );
}
