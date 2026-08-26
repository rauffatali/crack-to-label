import { Navigate } from 'react-router-dom'

import { consumeAnnotatorEntryIntent } from '../lib/annotatorEntryIntent'
import { loadWebSession } from '../lib/sessionPersistence'
import { useStore } from '../store'
import AnnotatorPage from './AnnotatorPage'

/**
 * Keep newly loaded datasets in Setup until the user explicitly chooses
 * Standard annotation or Human Loop review. Existing/restored annotation
 * sessions remain resumable without an extra prompt.
 */
export default function AnnotatorEntryGate() {
  const images = useStore((state) => state.images)
  const session = loadWebSession()
  const intent = consumeAnnotatorEntryIntent()

  if (images.length === 0) return <Navigate to="/setup" replace />
  if (session?.lastImageId != null || intent) return <AnnotatorPage />
  return <Navigate to="/setup" replace />
}
