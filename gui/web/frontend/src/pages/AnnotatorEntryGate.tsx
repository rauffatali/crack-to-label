import { useEffect, useState } from 'react'
import { Navigate } from 'react-router-dom'

import { consumeAnnotatorEntryIntent } from '../lib/annotatorEntryIntent'
import { ensureAnnotatorResumeAlignment } from '../lib/annotatorResumeAlignment'
import { loadWebSession } from '../lib/sessionPersistence'
import { useStore } from '../store'
import AnnotatorPage from './AnnotatorPage'

/**
 * Keep newly loaded datasets in Setup until the user explicitly chooses
 * Standard annotation or Human Loop review. Existing/restored annotation
 * sessions remain resumable without an extra prompt.
 *
 * Before rendering Annotator, reconcile the Setup-owned browser dataset with
 * the backend's process-local dataset and validate the remembered image id.
 * This prevents a stale image index from reaching /api/images/{id} after a
 * backend restart or a Human Loop/Trainer transition.
 */
export default function AnnotatorEntryGate() {
  const images = useStore((state) => state.images)
  const addToast = useStore((state) => state.addToast)
  const session = loadWebSession()
  // consumeAnnotatorEntryIntent removes its sessionStorage token, so retain the
  // result in component state across the alignment render instead of consuming
  // it again on every React render.
  const [intent] = useState(() => consumeAnnotatorEntryIntent())
  const mayEnter = session?.lastImageId != null || Boolean(intent)
  const [alignment, setAlignment] = useState<'checking' | 'ready' | 'failed'>(
    mayEnter && images.length > 0 ? 'checking' : 'ready',
  )

  useEffect(() => {
    if (!mayEnter || images.length === 0) {
      setAlignment('ready')
      return
    }
    let active = true
    void ensureAnnotatorResumeAlignment()
      .then(() => {
        if (active) setAlignment('ready')
      })
      .catch((caught: unknown) => {
        if (!active) return
        const message = caught instanceof Error
          ? caught.message
          : 'The annotation session could not be restored safely.'
        addToast(message, 'error', 7000)
        setAlignment('failed')
      })
    return () => { active = false }
  }, [addToast, images.length, mayEnter])

  if (images.length === 0 || !mayEnter || alignment === 'failed') {
    return <Navigate to="/setup" replace />
  }
  if (alignment === 'checking') {
    return (
      <div className="flex h-full items-center justify-center bg-gray-900 text-sm text-gray-400">
        Restoring annotation session…
      </div>
    )
  }
  return <AnnotatorPage />
}
