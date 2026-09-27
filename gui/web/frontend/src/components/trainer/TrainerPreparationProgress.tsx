import { useEffect, useMemo, useState } from 'react'

type PreparationProgress = {
  active: boolean
  operation: string | null
  stage: string | null
  processed: number | null
  total: number | null
  current: number | null
  started_at: string | null
  updated_at: string | null
  completed_at: string | null
  success: boolean | null
}

function clockTime(value: string | null): string {
  if (!value) return '—'
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return '—'
  return parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

function elapsed(value: string | null, now: number): string {
  if (!value) return '—'
  const start = Date.parse(value)
  if (!Number.isFinite(start) || now < start) return '—'
  const seconds = Math.max(0, Math.floor((now - start) / 1000))
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const remainder = seconds % 60
  if (hours > 0) return `${hours}h ${minutes}m ${remainder}s`
  if (minutes > 0) return `${minutes}m ${remainder}s`
  return `${remainder}s`
}

function stageHint(operation: string | null, stage: string | null): string {
  if (operation === 'Preparing training snapshot') {
    if (stage === 'Checking images and annotations') {
      return 'Checking each selected image and annotation before any files are copied.'
    }
    if (stage === 'Building train/validation split') {
      return 'Confirming the exact training and validation membership.'
    }
    if (stage === 'Checking class coverage') {
      return 'Making sure the selected data still contains the expected classes.'
    }
    if (stage === 'Checking model files') {
      return 'Confirming the selected base model is still available and compatible.'
    }
    if (stage === 'Checking available storage') {
      return 'Confirming there is enough free space to create the fixed training copy.'
    }
    if (stage === 'Final checks') {
      return 'Finishing safety checks before the snapshot worker starts copying data.'
    }
    return 'Rechecking the frozen training plan before the snapshot worker starts.'
  }
  if (operation === 'Preparing training split') {
    return 'Checking the selected images and building the train/validation split.'
  }
  if (operation === 'Finalizing training data') {
    return 'Rechecking the current plan before it is frozen for snapshot creation.'
  }
  return 'The backend is preparing the next training step.'
}

function findValidationButton(): HTMLButtonElement | null {
  const buttons = Array.from(document.querySelectorAll<HTMLButtonElement>('button'))
  return buttons.find((button) => {
    const label = button.textContent?.trim()
    return label === 'Refresh validation'
      || label === 'Validate training draft'
      || label === 'Validation in progress…'
  }) ?? null
}

export default function TrainerPreparationProgress() {
  const [progress, setProgress] = useState<PreparationProgress | null>(null)
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    let mounted = true
    let requestInFlight = false

    const refresh = async () => {
      if (requestInFlight) return
      requestInFlight = true
      try {
        const response = await fetch('/api/trainer/preparation-progress', {
          headers: { Accept: 'application/json' },
          cache: 'no-store',
        })
        if (!response.ok) return
        const value = await response.json() as PreparationProgress
        if (mounted) setProgress(value)
      } catch {
        // Progress is supplementary. The main Trainer request remains authoritative.
      } finally {
        requestInFlight = false
      }
    }

    void refresh()
    const timer = window.setInterval(() => { void refresh() }, 600)
    return () => {
      mounted = false
      window.clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    const active = Boolean(progress?.active)
    document.documentElement.classList.toggle('trainer-preparation-progress-active', active)
    if (!active) return () => {
      document.documentElement.classList.remove('trainer-preparation-progress-active')
    }
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => {
      window.clearInterval(timer)
      document.documentElement.classList.remove('trainer-preparation-progress-active')
    }
  }, [progress?.active])

  useEffect(() => {
    const splitActive = Boolean(
      progress?.active && progress.operation === 'Preparing training split',
    )
    if (!splitActive) return

    let button: HTMLButtonElement | null = null
    let originalDisabled = false
    let originalLabel = ''

    const restore = (candidate: HTMLButtonElement | null) => {
      if (!candidate || !candidate.isConnected) return
      candidate.disabled = originalDisabled
      candidate.removeAttribute('aria-busy')
      if (!originalDisabled) candidate.removeAttribute('aria-disabled')
      candidate.textContent = originalLabel || 'Refresh validation'
    }

    const lock = () => {
      const candidate = findValidationButton()
      if (!candidate) return

      if (button !== candidate) {
        // React can replace the legacy button during a rerender. Restore an older
        // still-mounted element before tracking the replacement.
        restore(button)
        button = candidate
        originalDisabled = candidate.disabled
        originalLabel = candidate.textContent?.trim() ?? 'Refresh validation'
      }

      // Keep this idempotent. Repeated synchronization must not continually mutate
      // the DOM or consume the browser main thread during CPU-heavy preparation.
      if (!candidate.disabled) candidate.disabled = true
      if (candidate.getAttribute('aria-disabled') !== 'true') {
        candidate.setAttribute('aria-disabled', 'true')
      }
      if (candidate.getAttribute('aria-busy') !== 'true') {
        candidate.setAttribute('aria-busy', 'true')
      }
      if (candidate.textContent?.trim() !== 'Validation in progress…') {
        candidate.textContent = 'Validation in progress…'
      }
    }

    lock()
    // Do not use a MutationObserver here. The old observer watched document.body
    // and then changed textContent from inside its own callback, creating a
    // self-triggering mutation loop that could make Chrome report Page Unresponsive.
    const timer = window.setInterval(lock, 750)

    return () => {
      window.clearInterval(timer)
      restore(button)
    }
  }, [progress?.active, progress?.operation])

  const fraction = useMemo(() => {
    if (!progress?.active || progress.total == null || progress.total <= 0 || progress.processed == null) return null
    return Math.min(1, Math.max(0, progress.processed / progress.total))
  }, [progress])

  if (!progress?.active) return null

  const percent = fraction == null ? null : Math.round(fraction * 100)
  const hasImageCounter = progress.total != null && progress.total > 0 && progress.current != null

  return (
    <aside
      className="fixed right-3 top-3 z-[80] w-[min(31rem,calc(100vw-1.5rem))] rounded-2xl border border-blue-700/60 bg-gray-900/95 p-4 shadow-2xl backdrop-blur sm:right-5 sm:top-5"
      role="status"
      aria-live="polite"
      aria-label="Training preparation progress"
    >
      <div className="flex items-start gap-3">
        <span aria-hidden="true" className="mt-1 h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-blue-300/25 border-t-blue-300" />
        <div className="min-w-0 flex-1">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-gray-100">{progress.operation ?? 'Preparing training data'}</h3>
              <p className="mt-1 text-xs font-medium text-blue-200">{progress.stage ?? 'Working…'}</p>
              <p className="mt-1 text-[11px] leading-4 text-gray-400">{stageHint(progress.operation, progress.stage)}</p>
            </div>
            {percent != null && <span className="shrink-0 text-sm font-semibold text-blue-200">{percent}%</span>}
          </div>

          {hasImageCounter && (
            <p className="mt-2 text-sm font-medium text-gray-100">
              Processing image {progress.current} of {progress.total}
            </p>
          )}

          <div className="mt-3 h-2 overflow-hidden rounded-full bg-gray-800" aria-hidden="true">
            {fraction != null ? (
              <div className="h-full rounded-full bg-blue-500 transition-[width] duration-300" style={{ width: `${Math.max(2, fraction * 100)}%` }} />
            ) : (
              <div className="h-full w-2/5 animate-pulse rounded-full bg-blue-500/80" />
            )}
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[11px] text-gray-400">
            <span>Started at {clockTime(progress.started_at)}</span>
            <span>{elapsed(progress.started_at, now)} elapsed</span>
          </div>
          <p className="mt-2 text-[11px] leading-4 text-gray-500">
            The percentage is based on real processed images whenever an image total is available.
          </p>
        </div>
      </div>
    </aside>
  )
}
