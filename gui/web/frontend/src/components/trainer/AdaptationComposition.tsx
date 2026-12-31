import { useEffect, useRef, useState } from 'react'
import { api, type AdaptationSource, type CompositionReceipt, type TrainerAuthority } from '../../api/client'

function detail(error: unknown) {
  const response = error as { response?: { data?: { detail?: { message?: string } } } }
  return response.response?.data?.detail?.message ?? 'The composition could not be verified. Check the selected revisions and retry.'
}

export function CompositionMembership({ receipt }: { receipt: CompositionReceipt }) {
  return <details className="space-y-2 rounded-md border border-gray-700 p-3 text-sm">
    <summary className="cursor-pointer font-medium">Composed dataset membership</summary>
    <div>Replay from parent training data · {receipt.replay.count} images · seed {receipt.replay.seed}</div>
    {!!receipt.replay.excluded?.length && <details className="text-xs">
      <summary>{receipt.replay.excluded.length} replay examples excluded</summary>
      <ul>{receipt.replay.excluded.map(item => <li key={item.member_id}>{item.reason}</li>)}</ul>
    </details>}
    <p className="break-all text-xs text-gray-300">Parent checkpoint {receipt.parent.version_id} · {receipt.parent.role}</p>
    <ul className="space-y-1 text-xs">
      {receipt.contributions.map(row => <li key={row.scope + row.kind + row.role} className="break-all">
        {row.scope.slice(0, 12)} · {row.kind === 'replay' ? 'Replay' : 'Source'} · {row.role} · {row.source_members} {row.source_members === 1 ? 'source member' : 'source members'}
      </li>)}
    </ul>
    <ul className="max-h-56 divide-y divide-gray-700 overflow-auto text-xs">
      {Object.entries(receipt.members).map(([key, row]) => <li key={key} className="py-2">
        <span className="font-medium">{row.role === 'train' ? 'Training' : 'Validation'}</span>
        {row.origins.map(origin => <div key={origin.scope + origin.snapshot_id + origin.member_id} className="break-all">
          {origin.scope.slice(0, 12)} · {origin.source_path} · {origin.contribution === 'replay' ? 'Replay' : `${origin.feedback.length} reviewed observations`}
          {origin.ancestral_origins?.length ? <ul className="ml-3 text-gray-300">
            {origin.ancestral_origins.map(ancestor => <li key={ancestor.scope + ancestor.snapshot_id + ancestor.member_id}>
              Earlier source {ancestor.scope.slice(0, 12)} · Member {ancestor.member_id.slice(0, 12)}
            </li>)}
          </ul> : null}
        </div>)}
      </li>)}
    </ul>
    {receipt.independent_tests.length > 0 && <div className="space-y-1 text-xs">
      <p>Use the same independent test snapshot for each checkpoint you compare.</p>
      {receipt.independent_tests.map(item => <div key={item.snapshot_id} className="break-all">
        Partition {item.partition_id.slice(0, 12)} · <code>{item.snapshot_id}</code>
      </div>)}
    </div>}
  </details>
}

export default function AdaptationComposition({ authority, parent, disabled, onUse, onBusy }: {
  authority: TrainerAuthority
  parent: { id: string; role: 'best' | 'last' }
  disabled: boolean
  onUse: (snapshot: string, receipt: CompositionReceipt) => void
  onBusy: (busy: boolean) => void
}) {
  const [sources, setSources] = useState<AdaptationSource[] | null>(null)
  const [chosen, setChosen] = useState<Record<string, boolean>>({})
  const [unavailable, setUnavailable] = useState(0)
  const [useCorrected, setUseCorrected] = useState(false)
  const [seed, setSeed] = useState(42)
  const [count, setCount] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => { request.current?.abort(); onBusy(false) }, [onBusy])

  async function perform(action: (signal: AbortSignal) => Promise<void>) {
    request.current?.abort()
    const next = new AbortController()
    request.current = next
    setBusy(true)
    setError('')
    onBusy(true)
    try {
      await action(next.signal)
    } catch (issue) {
      if (!next.signal.aborted) setError(detail(issue))
    } finally {
      if (!next.signal.aborted) { setBusy(false); onBusy(false) }
    }
  }

  const selected = (sources ?? []).filter(row => row.partition_id in chosen)
  const locked = busy || disabled
  return <details className="space-y-3 rounded-md border border-gray-700 p-3 text-sm">
    <summary className="cursor-pointer font-medium">Compose data for fine-tuning</summary>
    <p className="text-gray-300">Combine frozen dataset partitions and optionally replay training images from this registered checkpoint. Fine-tuning starts a new optimizer state.</p>
    <button type="button" className="btn-secondary min-h-9" disabled={locked} onClick={() => void perform(async signal => {
      const result = await api.listAdaptationSources(authority, signal)
      if (!signal.aborted && result.project_scope === authority.project_scope) {
        setSources(result.sources)
        setUnavailable(result.unavailable_scopes?.length ?? 0)
      }
    })}>{sources ? 'Refresh source partitions' : 'Load source partitions'}</button>
    {unavailable > 0 && <p role="status" className="text-amber-200">
      Source partitions could not be verified in {unavailable} registered {unavailable === 1 ? 'project' : 'projects'}.
    </p>}
    {sources && (sources.length ? <ul className="max-h-64 divide-y divide-gray-700 overflow-auto">
      {sources.map(row => <li key={row.partition_id} className="space-y-2 py-2">
        <label className="flex items-start gap-2">
          <input type="checkbox" checked={row.partition_id in chosen} disabled={locked} onChange={event => {
            const next = { ...chosen }
            if (event.target.checked) next[row.partition_id] = false
            else delete next[row.partition_id]
            setChosen(next)
          }} />
          <span className="break-all">{row.dataset} · {row.partition_id.slice(0, 12)} · {row.counts.train} train, {row.counts.validation} validation, {row.counts.test} test</span>
        </label>
        {row.partition_id in chosen && <label className="ml-6 flex items-start gap-2 text-xs text-gray-300">
          <input type="checkbox" checked={chosen[row.partition_id]} disabled={locked}
            onChange={event => setChosen({ ...chosen, [row.partition_id]: event.target.checked })} />
          Require eligible reviewed feedback on every training image
        </label>}
      </li>)}
    </ul> : <p>Freeze a reviewed partition in Trainer for each source dataset.</p>)}
    {selected.length > 0 && <div className="flex flex-wrap items-end gap-3">
      <label>Replay training images
        <input className="input block w-40" type="number" min="0" max="2998" value={Number.isNaN(count) ? '' : count}
          disabled={locked} onChange={event => setCount(event.target.valueAsNumber)} />
      </label>
      <label>Replay seed
        <input className="input block w-40" type="number" min="0" max="4294967295" value={Number.isNaN(seed) ? '' : seed}
          disabled={locked} onChange={event => setSeed(event.target.valueAsNumber)} />
      </label>
      {count > 0 && <label className="flex items-center gap-2">
        <input type="checkbox" checked={useCorrected} disabled={locked} onChange={event => setUseCorrected(event.target.checked)} />
        Include currently approved annotation corrections in replay
      </label>}
      <button type="button" className="btn-primary min-h-9" disabled={locked || !Number.isInteger(count) || count < 0 ||
        count > 2998 || !Number.isInteger(seed) || seed < 0 || seed > 4294967295} onClick={() => void perform(async signal => {
          const result = await api.composeAdaptation(authority, {
            version_id: parent.id, role: parent.role, replay_count: count, replay_seed: seed,
            ...(count > 0 && useCorrected ? {use_corrected_replay: true} : {}),
            sources: selected.map(row => ({ scope: row.scope, partition_id: row.partition_id, require_feedback: chosen[row.partition_id] })),
          }, signal)
          if (!signal.aborted) onUse(result.snapshot_id, result.composition)
        })}>Freeze composed dataset</button>
    </div>}
    {busy && <p role="status">Verifying source and checkpoint evidence…</p>}
    {error && <p role="alert" className="text-amber-200">{error}</p>}
  </details>
}

