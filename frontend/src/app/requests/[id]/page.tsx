import { Suspense } from "react";
import { RequestView } from "@/components/request-view";

// The view reads the id with useParams() and fetches in the browser; Suspense lets the
// static shell prerender while the id streams in.
export default function RequestPage() {
  return (
    <Suspense fallback={<p className="text-stone-500">Loading…</p>}>
      <RequestView />
    </Suspense>
  );
}
