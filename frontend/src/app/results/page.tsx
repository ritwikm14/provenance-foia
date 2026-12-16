import { Card } from "@/components/ui";
import results from "@/data/results.json";

type Row = { label: string; v1: string; v2: string; note?: string };
type Section = { title: string; description: string; rows: Row[] };

export default function Results() {
  const sections = results.sections as Section[];
  return (
    <div className="max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Evaluation</h1>
        <p className="mt-2 text-stone-600">
          v2 (this system) against v1 (the earlier MVP), on the same corpus. Brackets are 95% bootstrap confidence
          intervals. Updated {results.updated}. Full write-up: <code className="text-sm">backend/eval/RESULTS.md</code>.
        </p>
      </div>
      {sections.map((s) => (
        <Card key={s.title} title={s.title}>
          <p className="mb-3 text-sm text-stone-600">{s.description}</p>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-stone-200 text-left text-xs uppercase tracking-wide text-stone-500">
                <th className="py-2 font-medium">Metric</th>
                <th className="py-2 font-medium">v1 (MVP)</th>
                <th className="py-2 font-medium">v2 (Provenance)</th>
              </tr>
            </thead>
            <tbody>
              {s.rows.map((r) => (
                <tr key={r.label} className="border-b border-stone-100 align-top">
                  <td className="py-2 pr-4">
                    {r.label}
                    {r.note && <div className="text-xs text-stone-500">{r.note}</div>}
                  </td>
                  <td className="py-2 pr-4 font-mono text-xs">{r.v1}</td>
                  <td className="py-2 font-mono text-xs">{r.v2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      ))}
    </div>
  );
}
