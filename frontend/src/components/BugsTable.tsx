import type { BugRow } from '../App'

function toCsv(data: BugRow[]): string {
  const header = ['Session ID', 'Node Name', 'Trap Type', 'Delta']
  const rows = data.map((item) => [item.sessionId, item.nodeName, item.trapType, item.delta])
  return [header, ...rows].map((row) => row.join(',')).join('\n')
}

export function BugsTable({ bugs }: { bugs: BugRow[] }) {
  const csvUrl = URL.createObjectURL(new Blob([toCsv(bugs)], { type: 'text/csv;charset=utf-8;' }))

  return (
    <div>
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">Discovered Bugs Summary</h2>
        <a
          href={csvUrl}
          download="fuzzing_report.csv"
          className="rounded-lg border border-slate-600 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-400 hover:bg-slate-700"
        >
          Download CSV
        </a>
      </div>

      <div className="overflow-x-auto rounded-lg border border-slate-700">
        <table className="min-w-full divide-y divide-slate-700 text-sm">
          <thead className="bg-slate-900/80 text-slate-300">
            <tr>
              <th className="px-3 py-2 text-left font-medium">Session ID</th>
              <th className="px-3 py-2 text-left font-medium">Node Name</th>
              <th className="px-3 py-2 text-left font-medium">Trap Type</th>
              <th className="px-3 py-2 text-left font-medium">Delta</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800 bg-slate-900/40 text-slate-200">
            {bugs.map((bug, index) => (
              <tr key={`${bug.sessionId}-${bug.nodeName}-${index}`}>
                <td className="px-3 py-2">{bug.sessionId}</td>
                <td className="px-3 py-2">{bug.nodeName}</td>
                <td className="px-3 py-2">{bug.trapType}</td>
                <td className="px-3 py-2">{bug.delta.toExponential(3)}</td>
              </tr>
            ))}
            {bugs.length === 0 && (
              <tr>
                <td className="px-3 py-6 text-center text-slate-400" colSpan={4}>
                  No bugs discovered in this run.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}

