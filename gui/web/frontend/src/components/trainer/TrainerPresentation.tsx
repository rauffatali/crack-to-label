// Presentation extracted from feature/trainer TrainerPage.tsx and PR #1
// (01533ff33fdb2c77cffc3847c777e0953190651b) TrainerPageV2.tsx.
// Current Trainer capabilities and receipts remain the only execution authority.
import type { ReactNode } from 'react'
import { IcoRefresh } from '../icons/Icons'

type WizardStep = 1 | 2 | 3 | 4 | 5
const STEPS: ReadonlyArray<{ id: WizardStep; label: string; short: string; helper: string }> = [
  { id: 1, label: 'Name your model', short: 'Name', helper: 'Give this training a clear identity.' },
  { id: 2, label: 'Choose model', short: 'Model', helper: 'Select what you want to train.' },
  { id: 3, label: 'Data & settings', short: 'Configure', helper: 'Configure initialization, data and training settings.' },
  { id: 4, label: 'Prepare training', short: 'Prepare', helper: 'Verify the training data and start training when ready.' },
  { id: 5, label: 'Train model', short: 'Train', helper: 'Follow recorded training progress.' },
]

export function TrainingProgressRail({ step: index, locked, busy, onStep }: {
  step: number
  locked: boolean
  busy: boolean
  onStep: (step: number) => void
}) {
  const step = (index + 1) as WizardStep
  // Only previously validated stages are navigable; a saved receipt locks them.
  const furthestStep = step
  const progress = furthestStep * 20
  const current = STEPS.find((item) => item.id === step) ?? STEPS[0]
  return (
    <nav aria-label="Training stages" className="sticky top-0 z-40 -mx-4 mb-5 border-y border-gray-700 bg-gray-900 px-4 py-3">
      <div className="mx-auto max-w-[1280px]">
        <div className="mb-2 flex items-center justify-between gap-3 text-xs">
          <div className="min-w-0">
            <span className="font-semibold text-gray-100">Viewing step {step} of 5 · {current.label}</span>
            <span className="ml-2 hidden text-gray-500 md:inline">{current.helper}</span>
          </div>
          <span className="shrink-0 font-medium text-blue-300">{locked ? "Configuration locked" : `Reached ${furthestStep}/5 · ${progress}%`}</span>
        </div>
        <div className="h-1.5 overflow-hidden rounded-full bg-gray-800" aria-label={`Training setup reached step ${furthestStep} of 5`}>
          <div className="h-full rounded-full bg-blue-500 transition-[width] duration-500" style={{ width: `${progress}%` }} />
        </div>
        <ol className="mt-2 flex gap-1 overflow-x-auto pb-1" aria-label="Training progress">
          {STEPS.map((item) => {
            const reached = item.id <= furthestStep
            const complete = item.id < furthestStep
            const active = item.id === step
            return (
              <li key={item.id} className="min-w-[5.5rem] flex-1 sm:min-w-[7.5rem]">
                <button
                  type="button"
                  disabled={!complete || locked || busy}
                  aria-label={`Step ${item.id}: ${item.label}${complete ? (locked ? ", locked" : ", completed") : ""}`}
                  onClick={() => { if (complete && !locked && !busy) onStep(item.id - 1) }}
                  className={[
                    'flex min-h-9 w-full items-center gap-2 rounded-md px-2.5 text-left text-xs transition',
                    active ? 'bg-blue-600 text-white shadow-sm' : complete ? 'bg-gray-800 text-gray-200 hover:bg-gray-700' : reached ? 'bg-gray-800/70 text-gray-200 hover:bg-gray-700' : 'text-gray-400',
                  ].join(' ')}
                  aria-current={active ? 'step' : undefined}
                  title={locked ? "Saved configuration is locked" : reached ? `Open ${item.label}` : `${item.label} has not been reached yet`}
                >
                  <span className={['flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] font-bold', active ? 'bg-white/15' : complete ? 'bg-emerald-900/60 text-emerald-300' : reached ? 'bg-blue-950/60 text-blue-300' : 'bg-gray-800'].join(' ')}>{complete ? '✓' : item.id}</span>
                  <span className="truncate font-medium">{item.short}</span>
                </button>
              </li>
            )
          })}
        </ol>
      </div>
    </nav>
  )
}

// Original Trainer family-card rendering; executable targets are supplied by the
// current capability endpoint, not by the annotation/inference catalog.
export function FamilyCard({ name, backend, category, available, selected, children }: {
  name: string
  backend: string
  category: string
  available: boolean
  selected: boolean
  children?: ReactNode
}) {
  return (
    <article aria-label={name} className={[
      'rounded-lg border bg-gray-900/50 p-3 min-w-0 motion-safe:transition-[border-color,box-shadow] motion-safe:duration-200',
      selected ? 'border-blue-400 ring-2 ring-blue-500/40' : 'border-gray-700',
    ].join(' ')}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="font-semibold text-gray-100 break-words">{name}</h3>
          <p className="text-xs text-gray-400 mt-0.5">{backend}</p>
        </div>
        <span className={`inline-flex rounded-full border px-2 py-0.5 text-xs font-medium ${available
          ? 'border-green-700/60 bg-green-950/30 text-green-200' : 'border-gray-600 bg-gray-800 text-gray-300'}`}>
          {available ? 'Training supported' : 'Training unavailable'}
        </span>
      </div>
      <dl className="mt-3 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-xs">
        <dt className="text-gray-500">Category</dt>
        <dd className="text-gray-300 break-words">{category}</dd>
        <dt className="text-gray-500">Local training</dt>
        <dd className="text-gray-300">{available ? 'Supported' : 'Unavailable'}</dd>
      </dl>
      {available ? children : <p className="mt-3 text-xs text-gray-400">No supported training target in this release.</p>}
    </article>
  )
}

export function TrainerRefreshButton({ onRefresh, disabled = false, label = 'Refresh' }: {
  onRefresh: () => void
  disabled?: boolean
  label?: string
}) {
  return <button type="button" className="btn-ghost h-9 w-9 shrink-0 p-0 text-gray-300 disabled:opacity-40"
    aria-label={label} title={label} disabled={disabled} onClick={onRefresh}>
    <IcoRefresh />
  </button>
}

// PR #1 ModelLibrary card: title/status, metadata, compact facts and detail disclosure.
export function ModelLibraryCard({ name, metadata, status, statusClass, expanded, onToggle, children, selector, note, footer, actions, ariaLabel }: {
  name: string
  metadata: ReactNode
  status: string
  statusClass: string
  expanded?: boolean
  onToggle?: () => void
  children: ReactNode
  selector?: ReactNode
  note?: ReactNode
  footer: ReactNode
  actions?: ReactNode
  ariaLabel?: string
}) {
  const content = <>
    <div className="flex flex-wrap items-start justify-between gap-2">
      <div className="min-w-0 flex-1">
        <div className="break-words text-base font-semibold leading-5 text-gray-100">{name}</div>
        <p className="mt-0.5 break-words text-xs text-gray-400">{metadata}</p>
      </div>
      <div className="flex flex-wrap items-center justify-end gap-2">
        {onToggle&&<button type="button" className="min-h-8 text-xs text-blue-300 underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-blue-400" aria-haspopup="dialog"
          aria-expanded={Boolean(expanded)} onClick={onToggle}>Details</button>}
        <span className={`rounded-full border px-2 py-0.5 text-xs capitalize ${statusClass}`}>{status}</span>
      </div>
    </div>
    <div className="mt-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
      {selector}
      <span className="min-w-0 text-xs text-gray-400">{footer}</span>
    </div>
    <div className="mt-2 grid grid-cols-[repeat(auto-fit,minmax(min(100%,15rem),1fr))] gap-x-4 gap-y-2 border-t border-gray-700 pt-2 text-sm">{children}</div>
    {note&&<div className="mt-1 space-y-1">{note}</div>}
  </>
  return <article aria-label={ariaLabel} className={['min-w-0 rounded-lg border bg-gray-900/50 p-2.5 transition',
    expanded ? 'border-blue-400 ring-2 ring-blue-500/40' : 'border-gray-700 hover:border-gray-600'].join(' ')}>
    <div>{content}</div>
    {actions&&<div className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-gray-700 pt-2">
      {actions}
    </div>}
  </article>
}
