import { useState, type ChangeEvent } from 'react'
import { Cpu } from 'lucide-react'

const providerOptions = ['CPUExecutionProvider', 'DmlExecutionProvider']

function DropZone({
  label,
  acceptedText,
  onChange,
  fileName,
}: {
  label: string
  acceptedText: string
  onChange: (event: ChangeEvent<HTMLInputElement>) => void
  fileName: string
}) {
  return (
    <label className="block">
      <span className="mb-2 block text-sm font-medium text-slate-300">{label}</span>
      <input type="file" className="hidden" onChange={onChange} />
      <div className="cursor-pointer rounded-2xl border border-dashed border-slate-600 bg-[#1a1b20] p-4 text-center shadow-sm transition hover:border-slate-400 hover:bg-[#1f2026]">
        <p className="text-sm text-slate-200">{fileName || 'Drag & drop or click to upload'}</p>
        <p className="mt-1 text-xs text-slate-400">{acceptedText}</p>
      </div>
    </label>
  )
}

export type LaunchPayload = {
  modelFile: File | null
  seedFile: File | null
  campaignMode: boolean
  numSessions: number
  executionProvider: string
  mutationDepth: number
  toleranceTau: number
}

export function SidebarControls({
  onLaunch,
  running,
}: {
  onLaunch: (payload: LaunchPayload) => void
  running: boolean
}) {
  const [modelName, setModelName] = useState('')
  const [seedName, setSeedName] = useState('')
  const [modelFile, setModelFile] = useState<File | null>(null)
  const [seedFile, setSeedFile] = useState<File | null>(null)
  const [campaignMode, setCampaignMode] = useState(false)
  const [numSessions, setNumSessions] = useState(5)
  const [provider, setProvider] = useState(providerOptions[0])
  const [depth, setDepth] = useState(50)
  const [tau, setTau] = useState(1e-4)

  return (
    <aside className="flex h-full min-h-0 w-[360px] shrink-0 flex-col rounded-3xl bg-[#111216] p-5 shadow-2xl shadow-black/50">
      <div className="mb-6 flex items-center gap-3">
        <div className="rounded-xl bg-violet-900 p-2 text-white">
          <Cpu size={18} />
        </div>
        <div>
          <p className="text-xs uppercase tracking-[0.18em] text-slate-400">Fuzzing Console</p>
          <h2 className="text-xl font-semibold text-slate-100">FuzzDL</h2>
        </div>
      </div>

      <div className="flex-1 space-y-6 overflow-y-auto pr-1">
        <div className="space-y-6">
          <DropZone
            label="Upload ONNX Model"
            acceptedText=".onnx"
            fileName={modelName}
            onChange={(event) => {
              const file = event.target.files?.[0] ?? null
              setModelFile(file)
              setModelName(file?.name ?? '')
            }}
          />
          <DropZone
            label="Seed Inputs (.npz)"
            acceptedText=".npz"
            fileName={seedName}
            onChange={(event) => {
              const file = event.target.files?.[0] ?? null
              setSeedFile(file)
              setSeedName(file?.name ?? '')
            }}
          />
        </div>

        <div className="space-y-6">
          <label className="flex items-center justify-between rounded-2xl border border-slate-700/70 bg-[#1a1b20] px-3 py-2.5">
            <span className="text-sm text-slate-200">Enable Campaign Mode</span>
            <input
              type="checkbox"
              checked={campaignMode}
              onChange={(event) => setCampaignMode(event.target.checked)}
              className="h-4 w-4 rounded border-slate-500 bg-slate-900 text-purple-500 focus:ring-purple-500"
            />
          </label>

          {campaignMode && (
            <label className="block">
              <span className="mb-2 block text-sm font-medium text-slate-200">Number of Sessions</span>
              <input
                type="number"
                min={2}
                max={100}
                value={numSessions}
                onChange={(event) => setNumSessions(Number(event.target.value))}
                className="w-full rounded-2xl border border-slate-700/70 bg-[#1a1b20] px-3 py-2.5 text-slate-100 outline-none ring-0 focus:border-purple-500 focus:ring-1 focus:ring-purple-500/50"
              />
            </label>
          )}

          <label className="block">
            <span className="mb-2 block text-sm font-medium text-slate-200">Execution Provider</span>
            <select
              value={provider}
              onChange={(event) => setProvider(event.target.value)}
              className="w-full rounded-2xl border border-slate-700/70 bg-[#1a1b20] px-3 py-2.5 text-slate-100 outline-none focus:border-purple-500 focus:ring-1 focus:ring-purple-500/50"
            >
              {providerOptions.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-sm font-medium text-slate-200">Mutation Depth</span>
              <span className="text-xs text-slate-300">{depth}</span>
            </div>
            <input
              type="range"
              min={1}
              max={100}
              value={depth}
              onChange={(event) => setDepth(Number(event.target.value))}
              className="fuzz-range w-full"
            />
          </label>

          <label className="block">
            <span className="mb-2 block text-sm font-medium text-slate-200">Tolerance (Tau)</span>
            <input
              type="number"
              step="0.0001"
              value={tau}
              onChange={(event) => setTau(Number(event.target.value))}
              className="w-full rounded-2xl border border-slate-700/70 bg-[#1a1b20] px-3 py-2.5 text-slate-100 outline-none focus:border-purple-500 focus:ring-1 focus:ring-purple-500/50"
            />
          </label>
        </div>
      </div>

      <button
        type="button"
        disabled={running || !modelFile}
        onClick={() =>
          onLaunch({
            modelFile,
            seedFile,
            campaignMode,
            numSessions,
            executionProvider: provider,
            mutationDepth: depth,
            toleranceTau: tau,
          })
        }
        className="mt-5 rounded-full border border-violet-900 bg-violet-900 px-5 py-3.5 text-sm font-semibold uppercase tracking-wide text-white transition hover:bg-violet-900 disabled:cursor-not-allowed disabled:border-slate-700 disabled:bg-slate-800 disabled:text-slate-400"
      >
        {running ? 'Testing...' : 'Start Testing'}
      </button>
    </aside>
  )
}

