import { useState } from 'react'
import { api } from '../api/client'

type Candidate = Awaited<ReturnType<typeof api.getTrainerApprovalCandidates>>[number]

export default function TrainingApprovalPanel({ scope, onApproval }: { scope: string; onApproval: () => Promise<void> }) {
  const [rows, setRows] = useState<Candidate[]>([])
  const [loaded, setLoaded] = useState(false)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')

  async function reload() {
    setBusy(true)
    try {
      setRows(await api.getTrainerApprovalCandidates())
      setLoaded(true)
      setMessage('')
    } catch {
      setMessage('Annotation readiness could not be loaded.')
    } finally {
      setBusy(false)
    }
  }

  async function update(row: Candidate, action: 'adopt' | 'approve') {
    if (!row.current_raw_identity || busy) return
    setBusy(true)
    try {
      if (action === 'adopt') {
        await api.adoptTrainerOutput(scope, row.image_id, row.current_raw_identity)
      } else {
        await api.approveTrainerOutput(scope, row.image_id, row.current_raw_identity, row.annotation_mode === 'empty')
        await onApproval()
      }
      await reload()
    } catch {
      setMessage('The annotation changed or is no longer available. Reload before continuing.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <details className="rounded border border-gray-700 p-3">
      <summary className="cursor-pointer">Review dataset approvals</summary>
      <p className="my-2 text-sm text-gray-400">Review annotations in the annotator before approving them for training.</p>
      <button type="button" className="btn-secondary" disabled={busy} onClick={() => { void reload() }}>
        {loaded ? 'Reload pending images' : 'Show pending images'}
      </button>
      {message && <p role="status" className="my-2 text-amber-300">{message}</p>}
      {loaded && !rows.length && <p className="my-2">No pending images found.</p>}
      <ul className="mt-2 max-h-52 overflow-y-auto">
        {rows.map(row => <li key={row.stable_image_id} className="flex flex-wrap items-center justify-between gap-2 p-2">
          <span className="break-all text-sm">{row.normalized_rel_path} · {row.state.replace(/_/g, ' ')}</span>
          {row.current_raw_identity && (row.state === 'requires_adoption' || row.state === 'stale') &&
            <button type="button" className="btn-secondary" disabled={busy} onClick={() => { void update(row, 'adopt') }}>
              Adopt current annotations
            </button>}
          {row.current_raw_identity && row.state === 'awaiting_approval' && row.annotation_mode !== 'unknown' &&
            <button type="button" className="btn-secondary" disabled={busy} onClick={() => { void update(row, 'approve') }}>
              {row.annotation_mode === 'empty' ? 'Confirm reviewed empty image' : 'Approve reviewed annotations'}
            </button>}
        </li>)}
      </ul>
    </details>
  )
}
