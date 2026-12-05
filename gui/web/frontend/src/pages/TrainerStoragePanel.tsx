import { useEffect, useRef, useState } from 'react'
import { api, type TrainerReclamationKind, type TrainerReclamationPreview, type TrainerStorageInventory } from '../api/client'

const label = (text: string) => text.replace(/_/g, ' ')
const bytes = (value: number | null) => value === null ? 'Unavailable' : value < 1024
  ? `${value} B` : value < (1 << 20) ? `${(value / 1024).toFixed(1)} KiB` : `${(value / (1 << 20)).toFixed(1)} MiB`

export function TrainerStoragePanel() {
  const [inventory, setInventory] = useState<TrainerStorageInventory | null>(null)
  const [proposal, setProposal] = useState<TrainerReclamationPreview | null>(null)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [filter, setFilter] = useState('')
  const pending = useRef<AbortController | null>(null)
  useEffect(() => () => pending.current?.abort(), [])

  async function load() {
    pending.current?.abort()
    const request = new AbortController()
    pending.current = request
    setBusy(true)
    try {
      const current = await api.getTrainerCapabilities()
      const next = await api.getTrainerStorage(current, request.signal)
      if (!request.signal.aborted && next.project_scope === current.project_scope) setInventory(next)
    } catch {
      if (!request.signal.aborted) setMessage('Trainer storage inventory is unavailable.')
    } finally {
      if (!request.signal.aborted) setBusy(false)
    }
  }

  async function preview(kind: TrainerReclamationKind, id: string) {
    setBusy(true)
    setMessage('')
    setProposal(null)
    try {
      const current = await api.getTrainerCapabilities()
      if (current.project_scope !== inventory?.project_scope) throw new Error('Project changed.')
      const next = await api.previewTrainerReclamation(current, kind, id)
      if (next.project_scope !== current.project_scope || next.resource_id !== id || next.kind !== kind) {
        throw new Error('Resource changed.')
      }
      setProposal(next)
    } catch {
      setMessage('Cleanup preview could not verify this resource.')
    } finally {
      setBusy(false)
    }
  }

  async function confirm() {
    if (!proposal?.preview_token) return
    setBusy(true)
    try {
      const current = await api.getTrainerCapabilities()
      if (current.project_scope !== proposal.project_scope) throw new Error('Project changed.')
      const result = await api.confirmTrainerReclamation(current, proposal)
      if (result.project_scope !== current.project_scope || result.resource_id !== proposal.resource_id ||
          result.kind !== proposal.kind) {
        throw new Error('Resource changed.')
      }
      setMessage(`Reclaimed ${bytes(result.reclaimed_bytes)} from this ${label(result.kind)}.`)
    } catch {
      setMessage('Cleanup could not be completed. Refresh and preview the current resource state.')
    } finally {
      setProposal(null)
      await load()
    }
  }

  return <details className="space-y-3 rounded border border-gray-700 p-4" onToggle={event => {
    if (event.currentTarget.open && !inventory && !busy) void load()
  }}>
    <summary className="cursor-pointer font-semibold">Trainer storage</summary>
    <div className="flex flex-wrap items-center gap-3">
      <button className="btn-secondary" disabled={busy} onClick={() => { setMessage(''); void load() }}>Refresh storage</button>
      {inventory && <label>Resource type <select className="input" value={filter} onChange={event => setFilter(event.target.value)}>
        <option value="">All resources</option>
        {[...new Set(inventory.items.map(item => item.kind))].sort().map(kind =>
          <option value={kind} key={kind}>{label(kind)}</option>)}
      </select></label>}
    </div>
    {busy && <p role="status">Checking Trainer storage…</p>}
    {message && <p role="status">{message}</p>}
    {inventory && <>
      <p className="text-sm">Provider limit {inventory.limits.provider_reservations} reservations ·{' '}
        {bytes(inventory.limits.provider_bytes)} · Workspace limit {inventory.limits.workspace_slots} reservations ·{' '}
        {bytes(inventory.limits.project_workspace_bytes)} per project</p>
      {!inventory.items.length ? <p>No Trainer storage objects recorded.</p> :
        <div className="overflow-x-auto"><table className="w-full text-left text-sm">
          <thead><tr>{['Resource', 'State', 'Logical', 'Allocated', 'Reserved', 'Retained', 'Blocking references', ''].map(heading =>
            <th key={heading} className="p-2">{heading}</th>)}</tr></thead>
          <tbody>{inventory.items.filter(item => !filter || item.kind === filter).map(item =>
            <tr key={item.kind + item.id} className="border-t border-gray-700">
              <td className="p-2">{label(item.kind)} <code title={item.id}>{item.id.slice(0, 12)}</code></td>
              <td className="p-2">{label(item.state)}</td>
              <td className="p-2">{bytes(item.logical_bytes)}</td>
              <td className="p-2">{bytes(item.allocated_bytes)}</td>
              <td className="p-2">{bytes(item.reserved_bytes)}</td>
              <td className="p-2">{bytes(item.retained_bytes)}</td>
              <td className="p-2">{item.blocking_reasons.map(label).join(', ') || 'None'}</td>
              <td className="p-2">{(item.kind === 'provider_publication' || item.kind === 'workspace') &&
                (item.state === 'retained' || item.state === 'interrupted') &&
                <button className="btn-secondary" disabled={busy} onClick={() => {
                  if (item.kind === 'provider_publication' || item.kind === 'workspace') void preview(item.kind, item.id)
                }}>Preview cleanup</button>}</td>
            </tr>)}</tbody>
        </table></div>}
    </>}
    {proposal && <section aria-label="Cleanup preview" className="space-y-2 rounded border border-amber-700 p-3">
      <p>{label(proposal.kind)} <code className="break-all">{proposal.resource_id}</code></p>
      <p>{bytes(proposal.reclaimable_bytes)} of verified data available to reclaim.</p>
      {proposal.blocking_reasons.length > 0 && <p>{proposal.blocking_reasons.map(label).join(', ')}</p>}
      {proposal.references.length > 0 && <ul className="text-sm">{proposal.references.map(reference =>
        <li key={reference.kind + reference.id + reference.reason}>{label(reference.reason)} · <code>{reference.id}</code></li>)}</ul>}
      {proposal.preview_token && <button className="btn-secondary" disabled={busy}
        onClick={() => { void confirm() }}>Confirm cleanup</button>}
      <button className="btn-secondary ml-2" disabled={busy} onClick={() => setProposal(null)}>Cancel preview</button>
    </section>}
  </details>
}
