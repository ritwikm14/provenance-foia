// Renders a letter with clickable [C1] citations and highlighted redactions.

const TOKEN = /(\[C\d+\]|\[REDACTED [^\]]+\])/g;

export function Letter({ text, onCite }: { text: string; onCite?: (claimId: string) => void }) {
  const [body, sources] = text.split(/\n\s*Sources\s*\n/);
  return (
    <div className="space-y-4">
      <div className="whitespace-pre-wrap font-serif text-[15px] leading-7 text-stone-900">
        {body.split(TOKEN).map((part, i) => {
          if (/^\[C\d+\]$/.test(part)) {
            const id = part.slice(1, -1);
            return (
              <button
                key={i}
                onClick={() => onCite?.(id)}
                className="mx-0.5 rounded bg-sky-100 px-1 font-mono text-xs text-sky-800 hover:bg-sky-200"
                title="Show the evidence for this sentence"
              >
                {id}
              </button>
            );
          }
          if (part.startsWith("[REDACTED")) {
            return (
              <span key={i} className="rounded bg-stone-900 px-1 font-mono text-xs text-white" title="Proposed redaction">
                {part.slice(1, -1)}
              </span>
            );
          }
          return <span key={i}>{part}</span>;
        })}
      </div>
      {sources && (
        <div className="border-t border-stone-100 pt-3">
          <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-stone-500">Sources</p>
          <div className="whitespace-pre-wrap text-xs leading-5 text-stone-600">{sources}</div>
        </div>
      )}
    </div>
  );
}
