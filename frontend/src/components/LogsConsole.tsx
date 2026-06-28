import { useEffect, useRef } from 'react'

export function LogsConsole({ logs }: { logs: string[] }) {
  const containerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!containerRef.current) {
      return
    }
    containerRef.current.scrollTop = containerRef.current.scrollHeight
  }, [logs])

  return (
    <div
      ref={containerRef}
      className="h-full min-h-0 overflow-y-auto rounded-2xl bg-[#15181f] p-3 font-mono text-xs text-slate-300 shadow-2xl shadow-black/45"
    >
      {logs.map((line, index) => (
        <div key={`${index}-${line}`} className="mb-1 whitespace-pre-wrap break-all">
          {line}
        </div>
      ))}
    </div>
  )
}

