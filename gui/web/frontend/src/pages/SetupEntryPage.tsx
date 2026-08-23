import { useState } from 'react'
import { useNavigate } from 'react-router-dom'

import WorkflowStatusCard from '../components/miirag/WorkflowStatusCard'
import { loadWebSession } from '../lib/sessionPersistence'
import { useStore } from '../store'
import SetupPage from './SetupPage'

function ChoiceCard({
  title,
  description,
  actionLabel,
  onClick,
  primary = false,
}: {
  title: string
  description: string
  actionLabel: string
  onClick: () => void
  primary?: boolean
}) {
  return (
    <section className={`flex min-h-[180px] min-w-0 flex-col rounded-xl border p-5 ${primary ? 'border-blue-600/60 bg-blue-950/20' : 'border-gray-700 bg-gray-800/60'}`}>
      <h2 className="text-lg font-semibold text-gray-100">{title}</h2>
      <p className="mt-2 flex-1 text-sm leading-6 text-gray-400">{description}</p>
      <button type="button" className={primary ? 'btn-primary mt-5 min-h-11 w-full' : 'btn-secondary mt-5 min-h-11 w-full'} onClick={onClick}>
        {actionLabel} →
      </button>
    </section>
  )
}

export default function SetupEntryPage({
  backendReady = true,
  backendInstanceId = null,
}: {
  backendReady?: boolean
  backendInstanceId?: string | null
}) {
  const navigate = useNavigate()
  const images = useStore((state) => state.images)
  const [switchDataset, setSwitchDataset] = useState(false)
  const session = loadWebSession()
  const hasActiveDataset = images.length > 0

  if (!hasActiveDataset || switchDataset) {
    return (
      <div className="h-full min-h-0 overflow-y-auto bg-gray-900">
        {hasActiveDataset && (
          <div className="mx-auto max-w-xl px-4 pt-5">
            <button className="btn-secondary" type="button" onClick={() => setSwitchDataset(false)}>
              ← Keep current dataset
            </button>
          </div>
        )}
        <SetupPage backendReady={backendReady} backendInstanceId={backendInstanceId} />
      </div>
    )
  }

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-gray-900 text-gray-100">
      <main className="mx-auto max-w-6xl space-y-5 px-4 py-7 sm:px-6 lg:py-10">
        <header className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="text-xs font-semibold uppercase tracking-[0.16em] text-blue-300">Setup · Project entry</div>
            <h1 className="mt-2 text-2xl font-bold tracking-tight">What would you like to do?</h1>
            <p className="mt-2 max-w-3xl text-sm leading-6 text-gray-400">
              Setup owns the dataset and starts the workflow. Trainer owns training, Annotator owns annotation work, and Human Loop owns feedback-driven model evolution.
            </p>
          </div>
          <button type="button" className="btn-secondary min-h-11" onClick={() => setSwitchDataset(true)}>
            Change dataset
          </button>
        </header>

        <section className="rounded-xl border border-emerald-800/60 bg-emerald-950/15 p-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="min-w-0">
              <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-emerald-300">Active annotation session</div>
              <div className="mt-1 text-base font-semibold">{images.length} images loaded</div>
              {session?.datasetPath && <div className="mt-1 truncate text-xs text-gray-400" title={session.datasetPath}>{session.datasetPath}</div>}
              <p className="mt-2 text-sm text-gray-400">An annotation session is already available, so resuming it is the safest default.</p>
            </div>
            <button type="button" className="btn-primary min-h-11 shrink-0 px-5" onClick={() => navigate('/annotate')}>
              Resume annotation →
            </button>
          </div>
        </section>

        <WorkflowStatusCard hideWhenUnavailable />

        <div className="grid gap-4 md:grid-cols-3">
          <ChoiceCard
            title="Annotate or review"
            description="Open the existing Annotator exactly as it is. Human Loop review context is captured behind the scenes when the active workflow requires feedback."
            actionLabel="Open Annotator"
            onClick={() => navigate('/annotate')}
            primary
          />
          <ChoiceCard
            title="Train a model"
            description="Create a baseline, run an experiment, reuse a prepared snapshot, or recover an interrupted training run. Training remains independent from Human Loop when you want it to be."
            actionLabel="Open Trainer"
            onClick={() => navigate('/trainer')}
          />
          <ChoiceCard
            title="Improve with Human Loop"
            description="Configure feedback collection, follow the recommended review → train → evaluate → decide lifecycle, and keep model lineage clear across iterations."
            actionLabel="Open Human Loop"
            onClick={() => navigate('/human-loop')}
          />
        </div>

        <p className="text-center text-xs text-gray-600">
          You can move between these workspaces at any time; the project workflow state keeps the recommended next action consistent.
        </p>
      </main>
    </div>
  )
}
