import { useCallback, useEffect, useMemo, useState } from 'react'
import { useStore } from '../../store'
import {
  getMiiragDashboard,
  getMiiragJobs,
  miiragErrorMessage,
  startMiiragPrepare,
  startMiiragTrainV0,
} from '../../api/miirag'
import type { MiiragDashboardResponse, MiiragJob } from '../../types/miirag'

export default function MiiragOperationsPanel() {
  const addToast = useStore((s) => s.addToast)
  const [open, setOpen] = useState(true)
  const [jobs, setJobs] = useState<MiiragJob[]>([])
  const [dashboard, setDashboard] = useState<MiiragDashboardResponse | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const [nextJobs, nextDashboard] = await Promise.all([
        getMiiragJobs(),
        getMiiragDashboard(),
      ])
      setJobs(nextJobs)
      setDashboard(nextDashboard)
    } catch {
      // The main page already surfaces backend errors. Keep this status panel quiet.
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const running = useMemo(
    () => jobs.find((job) => job.status === 'queued' || job.status === 'running') ?? null,
    [jobs],
  )
  const latest = jobs[0] ?? null

  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => void refresh(), 1500)
    return () => window.clearInterval(timer)
  }, [running, refresh])

  const launch = async (kind: 'prepare' | 'train-v0') => {
    setBusy(true)
    try {
      const job = kind === 'prepare'
        ? await startMiiragPrepare()
        : await startMiiragTrainV0()
      setJobs((current) => [job, ...current.filter((item) => item.job_id !== job.job_id)])
      addToast(
        kind === 'prepare' ? 'Dataset preparation started' : 'V0 training started',
        'success',
        2500,
      )
      await refresh()
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 5000)
    } finally {
      setBusy(false)
    }
  }

  const configured = dashboard?.project.resolved.dataset.path?.trim() || ''
  const hasActive = Boolean(dashboard?.active_model)

  if (!open) {
    return (
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="fixed bottom-5 right-5 z-40 rounded-full border border-blue-700 bg-blue-900 px-4 py-2 text-xs font-semibold text-blue-100 shadow-xl hover:bg-blue-800"
      >
        MIIRAG Operations
      </button>
    )
  }

  return (
    <aside className="fixed bottom-5 right-5 z-40 w-[min(390px,calc(100vw-2.5rem))] rounded-xl border border-gray-600 bg-gray-850 bg-gray-800/95 shadow-2xl backdrop-blur">
      <div className="flex items-start gap-3 border-b border-gray-700 px-4 py-3">
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold text-gray-100">MIIRAG Operations</div>
          <div className="mt-0.5 text-[11px] text-gray-500">Normal workflow actions - no PowerShell/API commands required.</div>
        </div>
        <button type="button" className="text-gray-500 hover:text-gray-200" onClick={() => setOpen(false)} aria-label="Hide operations">×</button>
      </div>

      <div className="space-y-3 p-4">
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            className="btn-secondary text-xs"
            disabled={busy || Boolean(running) || !configured}
            onClick={() => void launch('prepare')}
            title={!configured ? 'Configure and save a dataset path first.' : 'Audit, freeze split, inspect masks and prepare YOLO data.'}
          >
            Prepare Dataset
          </button>
          <button
            type="button"
            className="btn-primary text-xs"
            disabled={busy || Boolean(running) || !configured || hasActive}
            onClick={() => void launch('train-v0')}
            title={hasActive ? 'A baseline/active model is already registered.' : 'Train, evaluate and register the configured V0 baseline.'}
          >
            Train V0
          </button>
        </div>

        {!configured && (
          <div className="rounded border border-amber-800 bg-amber-950/30 px-3 py-2 text-[11px] text-amber-200">
            Save a dataset path in MIIRAG Settings before starting an operation.
          </div>
        )}

        {running && (
          <div className="rounded border border-blue-800 bg-blue-950/30 px-3 py-2">
            <div className="flex items-center gap-2 text-xs font-medium text-blue-200">
              <span className="h-2 w-2 animate-pulse rounded-full bg-blue-400" />
              {running.kind}
            </div>
            <div className="mt-1 text-[11px] text-blue-300/80">{running.message || 'Running…'}</div>
            <div className="mt-1 text-[10px] text-gray-500">Keep the backend running until this job finishes.</div>
          </div>
        )}

        {!running && latest && (
          <div className={`rounded border px-3 py-2 ${latest.status === 'succeeded' ? 'border-emerald-800 bg-emerald-950/20' : latest.status === 'failed' ? 'border-red-800 bg-red-950/20' : 'border-gray-700 bg-gray-900/30'}`}>
            <div className="flex items-center justify-between gap-3">
              <div className="text-xs font-medium text-gray-200">{latest.kind}</div>
              <span className={`text-[10px] font-semibold uppercase ${latest.status === 'succeeded' ? 'text-emerald-300' : latest.status === 'failed' ? 'text-red-300' : 'text-gray-400'}`}>
                {latest.status}
              </span>
            </div>
            {latest.error && <div className="mt-1 break-words text-[11px] text-red-300">{latest.error}</div>}
            {!latest.error && latest.message && <div className="mt-1 text-[11px] text-gray-500">{latest.message}</div>}
          </div>
        )}

        <button type="button" className="w-full text-center text-[11px] text-gray-500 hover:text-gray-300" onClick={() => void refresh()}>
          Refresh operation status
        </button>
      </div>
    </aside>
  )
}
