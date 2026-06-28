export function MetricCard({
  label,
  value,
  valueClassName = 'text-white',
  progressPercent,
  progressClassName = 'bg-emerald-400',
}: {
  label: string
  value: string
  valueClassName?: string
  progressPercent?: number
  progressClassName?: string
}) {
  return (
    <article className="rounded-2xl bg-[#16121d] p-4 shadow-2xl shadow-black/45">
      <p className="text-xs uppercase tracking-[0.14em] text-slate-400">{label}</p>
      <p className={`mt-2 text-3xl font-bold ${valueClassName}`}>{value}</p>
      {typeof progressPercent === 'number' && (
        <div className="mt-3 h-2 w-full rounded-full bg-slate-800">
          <div
            className={`h-2 rounded-full ${progressClassName}`}
            style={{ width: `${Math.max(0, Math.min(100, progressPercent))}%` }}
          />
        </div>
      )}
    </article>
  )
}

