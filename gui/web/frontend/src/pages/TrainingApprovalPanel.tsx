import { useEffect, useRef, useState } from 'react'
import { api } from '../api/client'

export default function TrainingSourceImport({ scope, onImported, onBusyChange }: {
  scope: string; onImported: () => void; onBusyChange: (busy: boolean) => void
}) {
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [confirmImport, setConfirmImport] = useState(false)
  const [progress, setProgress] = useState('')
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => { request.current?.abort(); onBusyChange(false) }, [onBusyChange])
  function setPending(value: boolean) { setBusy(value); onBusyChange(value) }

  async function syncExisting() {
    if (busy || !confirmImport) return
    setConfirmImport(false)
    setPending(true)
    setMessage('')
    const controller = new AbortController()
    request.current?.abort()
    request.current = controller
    try {
      if (await api.getTrainerProject(controller.signal) !== scope) throw new Error('Project changed.')
      const { job_id } = await api.syncExport(['yolo_bbox', 'yolo_seg', 'metadata_json'], false, scope)
      for (let attempt = 0; attempt < 900; attempt++) {
        if (controller.signal.aborted) return
        const status = await api.getExportStatus(job_id)
        if (controller.signal.aborted) return
        setProgress(status.message || 'Preparing saved annotations...')
        if (status.done) {
          if (status.error) throw new Error('Export did not complete successfully.')
          if (await api.getTrainerProject(controller.signal) !== scope) throw new Error('Project changed.')
          setMessage('Current annotations saved. Select reviewed images below to approve them for training.')
          setProgress('')
          await onImported()
          return
        }
        await new Promise(resolve => setTimeout(resolve, 1000))
      }
      setMessage('Export status is still pending. Check the Annotator export status before retrying.')
    } catch {
      if (!controller.signal.aborted) setMessage('Could not complete the annotation export. Check the Annotator for unresolved review or export errors.')
    } finally {
      if (!controller.signal.aborted) { setProgress(''); setPending(false) }
    }
  }

  return <div className="mt-3 space-y-3 rounded-lg border border-gray-700 bg-gray-900/50 p-3">
    <p className="text-sm text-gray-300">Direct source training is not yet available in the current Trainer. Source annotations can be imported into Saved App Output, then reviewed and approved.</p>
    <button type="button" className="btn-secondary" disabled={busy} onClick={() => setConfirmImport(!confirmImport)}>Import existing dataset annotations</button>
    {confirmImport && <div className="space-y-2 rounded border border-amber-700/70 bg-gray-900/50 p-3">
      <p className="text-sm">Sync current annotations to app output. Source files are not changed; existing app-output files may be regenerated. Saved edits take precedence. Review and approve the exported images afterward.</p>
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn-primary" disabled={busy} onClick={() => { void syncExisting() }}>Confirm annotation export</button>
        <button type="button" className="btn-secondary" disabled={busy} onClick={() => setConfirmImport(false)}>Cancel</button>
      </div>
    </div>}
    {progress && <p role="status" className="text-sm text-blue-200">{progress}</p>}
    {message && <p role="status" className="text-sm text-amber-200">{message}</p>}
  </div>
}
