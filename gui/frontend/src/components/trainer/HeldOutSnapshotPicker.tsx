import { useEffect, useRef, useState } from 'react'
import { api, modelLakeError, type HeldOutCandidates, type TrainerCandidate, type TrainerCapabilities, type PartitionSummary, type TrainerStorageItem } from '../../api/client'
import {readSelectionDraft,writeDraft,clearDraft} from './evaluationDraft'

const canReview = (row: TrainerCandidate) => !!row.current_raw_identity &&
  ['requires_adoption', 'awaiting_approval', 'stale'].includes(row.state ?? '') &&
  row.reason_code !== 'review_required' && ['empty', 'nonempty'].includes(row.annotation_mode ?? '')
const ready = (row: TrainerCandidate) => row.eligible === true || canReview(row)
const sha = /^[0-9a-f]{64}$/

export default function HeldOutSnapshotPicker({ scope, excluded, value, onChange, onBusyChange, disabled, limit = 95, capability, draftKey }: {
  capability?: TrainerCapabilities; draftKey?:string|null; scope: string; excluded: string[]; value: string; onChange: (id: string) => void; disabled?: boolean; limit?: number; onBusyChange?: (busy: boolean) => void
}) {
  const [composed,setComposed]=useState<TrainerStorageItem[]>([])
  const [compositionError,setCompositionError]=useState(false)
  const [partitions,setPartitions]=useState<PartitionSummary[]>([])
  const [partitionError,setPartitionError]=useState('')
  const [inventory, setInventory] = useState<HeldOutCandidates | null>(null)
  const [chosen, setChosen] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState(false)
  const [confirmEmpty, setConfirmEmpty] = useState(false)
  const [restorationBlocked,setRestorationBlocked]=useState(false)
  const selectionKey=draftKey?draftKey+':selection':null
  const saved=useRef(readSelectionDraft(selectionKey))
  function persistSelection(ids:string[],current:HeldOutCandidates){
    const members=ids.flatMap(id=>{
      const row=current.items.find(item=>item.stable_image_id===id)
      return row?.current_raw_identity&&sha.test(row.current_raw_identity)?[{id,identity:row.current_raw_identity}]:[]
    })
    if(members.length!==ids.length)return false
    const draft={binding:current.dataset_binding,members}
    saved.current=draft
    if(selectionKey&&!writeDraft(selectionKey,draft)){
      setError('Selection could not be saved locally. Keep this page open until freezing is complete.')
    }
    return true
  }
  function changeSelection(ids:string[]){
    setChosen(ids);setConfirm(false);setConfirmEmpty(false)
    if(inventory&&!restorationBlocked)persistSelection(ids,inventory)
  }
  function clearSelection(){
    saved.current=null;clearDraft(selectionKey);setRestorationBlocked(false)
    setInventory(null);setChosen([]);setConfirm(false);setConfirmEmpty(false);setStatus('')
  }
  const choices = (inventory?.items ?? []).filter(row => !excluded.includes(row.stable_image_id))
  const selected = choices.filter(row => chosen.includes(row.stable_image_id))
  const needsReview = selected.filter(row => !row.eligible)
  const hasEmpty = needsReview.some(row => row.annotation_mode === 'empty')
  const overLimit = selected.length > limit
  const blocked = restorationBlocked || selected.some(row => !ready(row))

  const live = useRef<AbortController | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    live.current = controller
    saved.current=readSelectionDraft(selectionKey)
    setInventory(null); setChosen([]); setError(''); setStatus('');setRestorationBlocked(false)
    if(saved.current)void load()
    return () => { controller.abort(); onBusyChange?.(false) }
  }, [scope,selectionKey])

  useEffect(()=>{
    const request=new AbortController()
    setPartitions([]);setPartitionError('');setComposed([]);setCompositionError(false)
    if(capability?.partition_planner_version===1 && capability.project_scope===scope){
      void api.getTrainerPartitions(capability,request.signal).then(result=>{
        if(!request.signal.aborted && result.project_scope===scope)setPartitions(result.items)
      }).catch(issue=>{if(!request.signal.aborted)setPartitionError(modelLakeError(issue))})
      void api.getTrainerStorage(capability,request.signal).then(result=>{
        if(!request.signal.aborted && result.project_scope===scope) setComposed(result.items.filter(item=>
          item.kind==='snapshot' && item.state==='retained' && item.details?.composition_kind==='independent_test'))
      }).catch(()=>{if(!request.signal.aborted)setCompositionError(true)})
    }
    return ()=>request.abort()
  },[scope,capability?.control_token,capability?.partition_planner_version])

  const blockedPartition=(plan:PartitionSummary)=>plan.counts.test>limit || plan.test_member_ids.some(id=>excluded.includes(id))
  async function load() {
    const signal = live.current?.signal
    if (!signal || signal.aborted) return
    onBusyChange?.(true); setBusy(true); setError(''); setStatus('Checking saved test annotations…')
    try {
      const result = await api.getHeldOutCandidates(scope, signal)
      if (signal.aborted) return
      setInventory(result)
      const candidates = result.items.filter(row => !excluded.includes(row.stable_image_id) && ready(row))
      const previous=saved.current
      if(previous){
        const ids=previous.members.filter(item=>candidates.some(row=>row.stable_image_id===item.id&&
          row.current_raw_identity===item.identity)).map(item=>item.id)
        const changed=previous.binding!==result.dataset_binding||ids.length!==previous.members.length
        setChosen(ids);setRestorationBlocked(changed)
        if(changed)setStatus('Saved test selection has changed or missing annotations. Review and confirm the current selection before freezing.')
        else {persistSelection(ids,result);setStatus('Saved selection restored. Completed approvals were checked; review any outstanding approvals before continuing.')}
      }else{
        const ids=candidates.length<=limit?candidates.map(row=>row.stable_image_id):[]
        setChosen(ids);setRestorationBlocked(false);persistSelection(ids,result);setStatus('')
      }
      setConfirm(false); setConfirmEmpty(false)
    } catch (issue) { if (!signal.aborted) { setError(modelLakeError(issue)); setStatus('') } }
    finally { if (!signal.aborted) { setBusy(false); onBusyChange?.(false) } }
  }

  async function freeze() {
    if (!inventory || !selected.length || overLimit || blocked ||
        (needsReview.length > 0 && (!confirm || (hasEmpty && !confirmEmpty)))) return
    const signal = live.current?.signal
    if (!signal || signal.aborted) return
    persistSelection(chosen,inventory)
    onBusyChange?.(true); onChange(''); setBusy(true); setError(''); setStatus('Verifying test annotations…')
    try {
      const verified = new Map(selected.filter(row => row.eligible).map(row => [row.stable_image_id, row]))
      // Older backends retain the 20-member request limit.
      const batchSize=capability?.held_out_approval_batch_limit===95?95:20
      for (let offset = 0; offset < needsReview.length; offset += batchSize) {
        const batch = needsReview.slice(offset, offset + batchSize)
        const result = await api.approveReviewedTrainerOutput(scope, inventory.dataset_binding, batch, 'held_out_evaluation')
        if (signal.aborted) return
        if (result.failed.length || result.items.length !== batch.length)
          throw new Error(result.failed[0]?.message ?? 'Not all test approvals were verified.')
        for (const row of result.items) {
          const expected = batch.find(item => item.stable_image_id === row.stable_image_id)
          if (!expected || !row.eligible || row.current_raw_identity !== expected.current_raw_identity ||
              row.approved_identity !== expected.current_raw_identity || verified.has(row.stable_image_id))
            throw new Error('Test annotation identity changed.')
          verified.set(row.stable_image_id, row)
        }
        setInventory(old=>old?{...old,items:old.items.map(row=>verified.get(row.stable_image_id)??row)}:old)
        setStatus(`${verified.size} / ${selected.length} test approvals verified…`)
      }
      if (verified.size !== selected.length) throw new Error('Incomplete test approval response.')
      setStatus('Freezing the selected test images and annotations…')
      const id = await api.prepareSelectedTrainerSnapshot(scope, inventory.dataset_binding,
        selected.map(row => verified.get(row.stable_image_id)!),undefined,capability?.held_out_freeze_version===1)
      if (signal.aborted) return
      if (!sha.test(id)) throw new Error('Invalid snapshot response.')
      onChange(id)
      setStatus(`Frozen test snapshot: ${selected.length} images. Reuse this ID for other runs.`)
      saved.current=null;clearDraft(selectionKey)
      setInventory(null); setConfirm(false); setConfirmEmpty(false)
    } catch (issue) {
      if (signal.aborted) return
      setError(issue instanceof Error ? issue.message : modelLakeError(issue))
      setStatus('Refresh the test images before retrying. Completed approvals remain saved.')
    } finally { if (!signal.aborted) { setBusy(false); onBusyChange?.(false) } }
  }

  const locked = !!disabled || busy
  return <section className="space-y-3 rounded-md border border-gray-700 bg-gray-900/35 p-3" aria-label="Held-out test snapshot">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h4 className="text-sm font-semibold">Held-out test dataset</h4>
      <button type="button" className="btn-secondary text-sm" disabled={locked} onClick={() => void load()}>
        {inventory ? 'Refresh test images' : 'Load test-folder images'}
      </button>
    </div>
    <p className="text-xs text-gray-400">Use the same frozen snapshot for every checkpoint you compare. Test/testing folders are excluded from new training; the evaluator also checks for overlapping training or validation inputs.</p>
    {partitions.length>0&&<label className="block text-sm">Frozen dataset partition
      <select className="input block w-full" disabled={locked} value={partitions.some(plan=>plan.test_snapshot_id===value)?value:''}
        onChange={event=>{onChange(event.target.value);clearSelection()}}>
        <option value="">Choose a reusable held-out set</option>
        {partitions.map(plan=><option key={plan.partition_id} value={plan.test_snapshot_id} disabled={blockedPartition(plan)}>
          {plan.partition_id.slice(0,12)} - {plan.counts.test} test images{plan.counts.test>limit?' (exceeds evaluation limit)':plan.test_member_ids.some(id=>excluded.includes(id))?' (overlaps this run)':''}
        </option>)}
      </select>
      <span className="text-xs text-gray-400">Works with unpartitioned source folders as well. A frozen test set is never silently truncated.</span>
    </label>}
    {composed.length>0&&<label className="block text-sm">Composition test snapshot
      <select className="input block w-full" disabled={locked} value={composed.some(item=>item.id===value)?value:''}
        onChange={event=>{onChange(event.target.value);clearSelection()}}>
        <option value="">Choose a test snapshot from composition</option>
        {composed.map(item=><option key={item.id} value={item.id} disabled={(item.details?.member_count??0)>limit}>
          {item.id.slice(0,12)} · {item.details?.member_count??'Unknown number of'} images
        </option>)}
      </select>
    </label>}
    {compositionError&&<p className="text-xs text-amber-300">Composition test snapshots are currently unavailable.</p>}
    {partitionError&&<p className="text-xs text-amber-300">Could not load frozen partitions: {partitionError}</p>}
    <label className="block text-sm">Reuse frozen snapshot ID
      <input className="input block w-full font-mono text-xs" value={value} disabled={locked}
        onChange={event => {onChange(event.target.value.trim());clearSelection()}} placeholder="64-character snapshot ID" />
    </label>
    {value && sha.test(value) && <button type="button" className="btn-ghost text-xs" onClick={() => void navigator.clipboard.writeText(value)}>Copy snapshot ID</button>}
    {inventory && <>
      <p className="text-sm">{inventory.total_test_images} test-folder images · {choices.filter(row => row.eligible).length} approved · {choices.filter(canReview).length} need approval · {selected.length} selected</p>
      {inventory.total_test_images > inventory.items.length && <p className="text-xs text-amber-300">{inventory.total_test_images - inventory.items.length} images have no saved output evidence and cannot yet be evaluated.</p>}
      {selected.length < inventory.total_test_images && <p className="text-xs text-gray-400">This selection is a subset, not the full test folder.</p>}
      {choices.length < inventory.items.length && <p className="text-xs text-amber-300">Images in this run's source training or validation split are excluded.</p>}
      {!choices.length && <p className="text-sm text-gray-400">No saved test candidates found. You can reuse an existing independent snapshot.</p>}
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn-secondary text-xs" disabled={locked || choices.filter(ready).length > limit}
          onClick={() => changeSelection(choices.filter(ready).map(row => row.stable_image_id))}>Select all reviewed</button>
        <button type="button" className="btn-ghost text-xs" disabled={locked} onClick={() => changeSelection([])}>Clear</button>
        <span className="text-xs text-gray-400 self-center">Maximum {limit} images for this evaluation</span>
      </div>
      <div className="max-h-52 overflow-auto divide-y divide-gray-800">
        {choices.map(row => <label key={row.stable_image_id} className="flex items-center gap-2 py-2 text-xs">
          <input type="checkbox" checked={chosen.includes(row.stable_image_id)} disabled={locked || !ready(row)}
            onChange={event => changeSelection(event.target.checked ? [...chosen,row.stable_image_id] : chosen.filter(id=>id!==row.stable_image_id))} />
          <span className="flex-1 break-all">{row.normalized_rel_path}</span>
          <span className={row.eligible ? 'text-emerald-300' : 'text-gray-400'}>{row.eligible ? 'Approved' : canReview(row) ? 'Needs approval' : (row.reason_code ?? 'Blocked').replace(/_/g, ' ')}</span>
        </label>)}
      </div>
      {restorationBlocked&&<div className="space-y-2 rounded-md border border-amber-700 p-3 text-xs text-amber-200">
        <p>Some saved selections no longer match their reviewed annotations. Confirm the current selection explicitly; unchanged approvals can be reused.</p>
        <button type="button" className="btn-secondary text-xs" disabled={locked||overLimit} onClick={()=>{
          if(persistSelection(chosen,inventory)){setRestorationBlocked(false);setConfirm(false);setConfirmEmpty(false);setStatus('Current selection confirmed.')}
        }}>Confirm current selection</button>
      </div>}
      {needsReview.length > 0 && <label className="block text-xs"><input type="checkbox" className="mr-2" checked={confirm} disabled={locked}
        onChange={event => setConfirm(event.target.checked)} />I confirm the current saved annotations for these {needsReview.length} held-out images are reviewed and may be approved for evaluation.</label>}
      {hasEmpty && <label className="block text-xs"><input type="checkbox" className="mr-2" checked={confirmEmpty} disabled={locked}
        onChange={event => setConfirmEmpty(event.target.checked)} />Confirm that the selected empty test images truly contain no target.</label>}
      {overLimit && <p className="text-xs text-amber-300">Reduce the selection to {limit} or fewer images.</p>}
      <button type="button" className="btn-secondary" disabled={locked || !selected.length || overLimit || blocked || (needsReview.length > 0 && (!confirm || (hasEmpty && !confirmEmpty)))}
        onClick={() => void freeze()}>Freeze selected test set</button>
    </>}
    {status && <p role="status" className="text-xs text-blue-200">{status}</p>}
    {error && <p role="alert" className="text-sm text-amber-300">{error}</p>}
  </section>
}
