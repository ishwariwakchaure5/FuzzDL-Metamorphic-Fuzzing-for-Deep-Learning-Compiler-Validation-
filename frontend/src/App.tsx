import { useEffect, useMemo, useRef, useState } from 'react'
import { LogsConsole } from './components/LogsConsole'
import { MetricCard } from './components/MetricCard'
import { SidebarControls, type LaunchPayload } from './components/SidebarControls'
import { TelemetryPlaceholder, type TelemetryPoint } from './components/TelemetryPlaceholder'

export type BugRow = {
  sessionId: number
  nodeName: string
  trapType: string
  delta: number
}

function App() {
  const [logs, setLogs] = useState<string[]>([])
  const [bugs, setBugs] = useState<BugRow[]>([])
  const [chartData, setChartData] = useState<TelemetryPoint[]>([])
  const [totalSessions, setTotalSessions] = useState(0)
  const [totalBugs, setTotalBugs] = useState(0)
  const [passRateValue, setPassRateValue] = useState(0)
  const [running, setRunning] = useState(false)
  const [showDetailsModal, setShowDetailsModal] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)
  const csvBlobUrlRef = useRef<string | null>(null)

  const passRate = useMemo(() => `${passRateValue.toFixed(1)}%`, [passRateValue])
  const csvDownloadUrl = useMemo(() => {
    if (csvBlobUrlRef.current) {
      URL.revokeObjectURL(csvBlobUrlRef.current)
      csvBlobUrlRef.current = null
    }
    const rows = [
      ['Session ID', 'Node Name', 'Trap Type', 'Delta'],
      ...bugs.map((bug) => [bug.sessionId, bug.nodeName, bug.trapType, bug.delta]),
    ]
    const csv = rows.map((row) => row.join(',')).join('\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }))
    csvBlobUrlRef.current = url
    return url
  }, [bugs])

  const appendLog = (line: string) => {
    setLogs((prev) => {
      const next = [...prev, line]
      return next.slice(-1000)
    })
  }

  const closeSocket = () => {
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
  }

  useEffect(
    () => () => {
      closeSocket()
      if (csvBlobUrlRef.current) {
        URL.revokeObjectURL(csvBlobUrlRef.current)
      }
    },
    [],
  )

  const handleLaunch = async (payload: LaunchPayload) => {
    if (!payload.modelFile || running) {
      return
    }
    closeSocket()
    setRunning(true)
    setLogs([])
    setBugs([])
    setChartData([])
    setTotalSessions(payload.campaignMode ? payload.numSessions : 1)
    setTotalBugs(0)
    setPassRateValue(0)

    try {
      const apiBase = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'
      const formData = new FormData()
      formData.append('model_file', payload.modelFile)
      if (payload.seedFile) {
        formData.append('seed_file', payload.seedFile)
      }
      formData.append('campaign_mode', String(payload.campaignMode))
      formData.append('num_sessions', String(payload.numSessions))
      formData.append('execution_provider', payload.executionProvider)
      formData.append('mutation_depth', String(payload.mutationDepth))
      formData.append('tolerance_tau', String(payload.toleranceTau))

      const createResp = await fetch(`${apiBase}/api/fuzz`, {
        method: 'POST',
        body: formData,
      })
      if (!createResp.ok) {
        const detail = await createResp.text()
        throw new Error(`Failed to start fuzzing job: ${detail}`)
      }

      const createJson = (await createResp.json()) as { ws_path: string }
      const wsBase = apiBase.replace(/^http/, 'ws')
      const wsUrl = createJson.ws_path.startsWith('ws') ? createJson.ws_path : `${wsBase}${createJson.ws_path}`
      const socket = new WebSocket(wsUrl)
      wsRef.current = socket

      socket.onopen = () => appendLog('WebSocket connected. Streaming started.')

      socket.onmessage = (event) => {
        const packet = JSON.parse(event.data) as {
          type: string
          message?: string
          iteration?: number
          delta?: number
          data?: Record<string, unknown>
        }
        if (packet.type === 'log' && packet.message) {
          appendLog(packet.message)
          return
        }
        if (packet.type === 'chart_update' && typeof packet.iteration === 'number' && typeof packet.delta === 'number') {
          setChartData((prev) => {
            const next = [...prev, { iteration: packet.iteration!, delta: packet.delta! }]
            return next.slice(-1500)
          })
          return
        }
        if (packet.type === 'bug_found' && packet.data) {
          const bug = packet.data
          const row: BugRow = {
            sessionId: Number(bug.session_id ?? 0),
            nodeName: String(bug.node_name ?? '<unknown>'),
            trapType: String(bug.trap_type ?? '<unknown>'),
            delta: Number(bug.delta ?? 0),
          }
          setBugs((prev) => [...prev, row])
          return
        }
        if (packet.type === 'summary' && packet.data) {
          setTotalSessions(Number(packet.data.total_sessions ?? 0))
          setTotalBugs(Number(packet.data.bugs_found ?? 0))
          setPassRateValue(Number(packet.data.pass_rate ?? 0))
          appendLog('Fuzzing run complete.')
        }
      }

      socket.onerror = () => appendLog('WebSocket error encountered.')
      socket.onclose = () => {
        appendLog('WebSocket disconnected.')
        setRunning(false)
      }
    } catch (error) {
      appendLog(error instanceof Error ? error.message : 'Unknown error while starting run.')
      setRunning(false)
    }
  }

  return (
    <div className="h-screen overflow-hidden bg-[#0b0b0f] text-slate-100">
      <div className="mx-auto flex h-full max-w-[1800px] gap-5 p-5">
        <SidebarControls onLaunch={handleLaunch} running={running} />

        <main className="flex min-h-0 min-w-0 flex-1 flex-col gap-4">
          <header className="flex flex-col items-center justify-center rounded-3xl bg-[#15161b] px-6 py-7 text-center shadow-2xl shadow-black/50">
            <p className="text-base font-semibold uppercase tracking-[0.2em] text-slate-400">FuzzDL</p>
            <h1 className="mt-2 text-4xl font-semibold tracking-tight text-white">AI Compiler Fuzzer Control Center</h1>
          </header>

          <section className="grid min-h-0 flex-1 grid-cols-1 gap-4 xl:grid-cols-2">
            <div className="flex min-h-0 flex-col rounded-3xl bg-[#15161b] p-5 shadow-2xl shadow-black/50">
              <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-200">Live Telemetry Chart</h2>
              <TelemetryPlaceholder data={chartData} />
            </div>
            <div className="flex min-h-0 flex-col rounded-3xl bg-[#15161b] p-5 shadow-2xl shadow-black/50">
              <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-200">Execution Logs</h2>
              <LogsConsole logs={logs} />
            </div>
          </section>

          <section className="rounded-3xl bg-[#15161b] p-5 shadow-2xl shadow-black/50">
            <div className="mb-4 flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">Executive Dashboard</h2>
              <div className="flex items-center gap-2">
                <a
                  href={csvDownloadUrl}
                  download="fuzzing_report.csv"
                  className="rounded-2xl border border-slate-600 bg-[#202229] px-3.5 py-2 text-xs font-semibold text-slate-100 transition hover:border-slate-500 hover:bg-[#272b33]"
                >
                  Download CSV
                </a>
                <button
                  type="button"
                  onClick={() => setShowDetailsModal(true)}
                  className="rounded-2xl border border-violet-900 bg-violet-900 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-violet-900"
                >
                  See Detailed Result
                </button>
              </div>
            </div>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
              <MetricCard label="Total Sessions" value={`${totalSessions}`} valueClassName="text-white" />
              <MetricCard label="Total Bugs Found" value={`${totalBugs}`} valueClassName="text-yellow-200" />
              <MetricCard
                label="Pass/Fail Rate"
                value={passRate}
                valueClassName="text-emerald-300"
                progressPercent={passRateValue}
                progressClassName="bg-emerald-400"
              />
              <MetricCard label="Telemetry Points" value={`${chartData.length}`} valueClassName="text-white" />
            </div>
          </section>
        </main>
      </div>

      {showDetailsModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#0b0b0f]/85 p-6 backdrop-blur-sm">
          <div className="flex h-[80vh] w-full max-w-6xl flex-col rounded-3xl bg-[#15161b] shadow-2xl shadow-black/50">
            <div className="flex items-center justify-between px-5 py-4">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-100">Detailed Bug Results</h3>
              <button
                type="button"
                onClick={() => setShowDetailsModal(false)}
                className="rounded-xl border border-slate-600 bg-[#202229] px-3 py-1 text-xs font-medium text-slate-100 transition hover:border-slate-500 hover:bg-[#272b33]"
              >
                Close
              </button>
            </div>
            <div className="min-h-0 flex-1 overflow-auto p-4">
              <div className="overflow-x-auto rounded-2xl bg-[#15161b] shadow-2xl shadow-black/45">
                <table className="min-w-full divide-y divide-slate-700 text-sm">
                  <thead className="bg-[#202229] text-slate-200">
                    <tr>
                      <th className="px-3 py-2 text-left font-medium">Session ID</th>
                      <th className="px-3 py-2 text-left font-medium">Node Name</th>
                      <th className="px-3 py-2 text-left font-medium">Trap Type</th>
                      <th className="px-3 py-2 text-left font-medium">Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 bg-[#15161b] text-slate-100">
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
                        <td className="px-3 py-10 text-center text-slate-400" colSpan={4}>
                          No detailed bug results for this run.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
