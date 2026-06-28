import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export type TelemetryPoint = {
  iteration: number
  delta: number
}

export function TelemetryPlaceholder({ data }: { data: TelemetryPoint[] }) {
  if (data.length === 0) {
    return (
      <div className="flex h-full min-h-0 flex-1 items-center justify-center rounded-2xl bg-[#15181f] shadow-2xl shadow-black/45">
        <div className="text-center">
          <p className="text-base font-medium text-slate-100">Telemetry stream idle</p>
          <p className="mt-1 text-sm text-slate-400">Launch a fuzzing run to begin chart updates.</p>
        </div>
      </div>
    )
  }

  return (
    <div className="h-full min-h-0 flex-1 rounded-2xl bg-[#15181f] p-2 shadow-2xl shadow-black/45">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data}>
          <XAxis
            dataKey="iteration"
            stroke="#9ca3af"
            tick={{ fill: '#d1d5db', fontSize: 12 }}
            tickLine={false}
            axisLine={false}
          />
          <YAxis
            stroke="#9ca3af"
            tick={{ fill: '#d1d5db', fontSize: 12 }}
            tickLine={false}
            axisLine={false}
            tickFormatter={(value) => Number(value).toExponential(1)}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: '#12131a',
              border: '1px solid #334155',
              color: '#f3f4f6',
            }}
            formatter={(value) => {
              const numeric = typeof value === 'number' ? value : Number(value ?? 0)
              return numeric.toExponential(6)
            }}
          />
          <Line
            type="monotone"
            dataKey="delta"
            stroke="#3e7bfa"
            strokeWidth={3}
            dot={false}
            activeDot={{ r: 4, fill: '#3e7bfa' }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

