import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {datasetDate,datasetName,newestDatasetFirst} from '../api/trainerDatasetLabels'
import { api, type LakeInventory, type TrainerReclamationKind, type TrainerReclamationPreview, type TrainerStorageInventory, type TrainerStorageItem } from '../api/client'
import { TrainerRefreshButton } from '../components/trainer/TrainerPresentation'
import {useStore} from '../store'
import {bindTrainerCache,peekTrainerDisplay,readTrainerDisplay} from '../api/trainerReadCache'

const label=(text:string)=>text.replace(/_/g,' ')
const bytes=(value:number|null|undefined)=>{
  if(value==null||!Number.isFinite(value))return 'Unavailable'
  if(value<1024)return `${value} B`
  if(value<1024**2)return `${(value/1024).toFixed(1)} KiB`
  if(value<1024**3)return `${(value/1024**2).toFixed(1)} MiB`
  return `${(value/1024**3).toFixed(2)} GiB`
}
const categories=[
  {id:'datasets',name:'Datasets',kinds:['snapshot','snapshot_preparation','provider_publication']},
  {id:'workspaces',name:'Training & evaluation workspaces',kinds:['workspace','execution_workspace']},
  {id:'models',name:'Checkpoints & registered models',kinds:['retained_checkpoint','model_artifact','model_version']},
  {id:'evidence',name:'Receipts & scientific evidence',kinds:['submission','preparation_journal','output_broker_journal','evaluation_evidence']},
] as const
const names:Record<string,string>={
  snapshot:'Frozen snapshot',snapshot_preparation:'Incomplete snapshot',provider_publication:'Prepared dataset',
  workspace:'Run workspace',execution_workspace:'Execution inputs',retained_checkpoint:'Workspace checkpoint',
  model_artifact:'Registered checkpoint bytes',model_version:'Registered model',submission:'Experiment receipt',
  preparation_journal:'Preparation record',output_broker_journal:'Output verification journal',evaluation_evidence:'Attached evaluation evidence',
}
const blockers:Record<string,string>={
  active_execution:'Active execution',pending_preparation:'Pending preparation',pending_evaluation:'Pending evaluation',
  linked_retry:'Needed for linked retry',registered_evaluation_dataset:'Needed for registered model evaluation',
  registered_checkpoint_custody:'Registered checkpoint custody',registered_copy_required:'Register a verified checkpoint copy first',
  retained_run_workspace:'Retained run evidence',retained_evaluation_dataset:'Required for evaluation of a retained run',snapshot_reclamation_unavailable:'Frozen snapshots are protected',
  retained_run_snapshot:'Used by a retained training run',retained_submission_snapshot:'Used by a retained experiment',
  retained_evaluation_snapshot:'Used by a retained evaluation',registered_model_snapshot:'Used by a registered model',
  retained_prepared_dataset:'Remove the dependent prepared dataset first',frozen_partition_snapshot:'Reserved by a frozen partition',
  snapshot_metadata_unverified:'Snapshot metadata could not be verified',
  snapshot_publication_dependency_unverified:'Prepared dataset dependencies could not be verified',
  snapshot_partition_dependency_unverified:'Partition dependencies could not be verified',
  unverified_preparation_owner:'Preparation ownership not verified',active_publication_identity_unknown:'Active dataset identity not verified',
  manual_intervention:'Manual recovery required',registered_or_unverified_custody:'Protected or unverified checkpoint custody',
  durable_operation_identity:'Durable operation identity',durable_preparation_evidence:'Durable preparation evidence',
  verified_run_history:'Verified run history',registered_model_history:'Registered model history',
  registered_evaluation_history:'Registered evaluation history',active_selection:'Active annotation selection',scientific_baseline:'Scientific baseline',
}
const resourceName=(kind:string)=>names[kind]??label(kind)
const reasonName=(reason:string)=>blockers[reason]??label(reason)
const canPreview=(item:TrainerStorageItem)=>['snapshot','provider_publication','workspace'].includes(item.kind)&&['retained','interrupted'].includes(item.state)
const itemKey=(item:{kind:string;id:string})=>item.kind+':'+item.id
const isHistorical=(item:TrainerStorageItem)=>['reclaimed','deleted'].includes(item.state)
const isDataset=(item:TrainerStorageItem)=>categories[0].kinds.some(kind=>kind===item.kind)
const itemName=(item:TrainerStorageItem|undefined,kind?:string)=>datasetName(item,resourceName(item?.kind??kind??'Resource'))
const roots=new Set(['snapshot','snapshot_preparation','provider_publication','workspace','execution_workspace','model_artifact'])
const resourceBytes=(items:TrainerStorageItem[])=>items.filter(item=>roots.has(item.kind)).reduce((sum,item)=>sum+item.logical_bytes,0)

type CleanupActivity = {
  mode:'preview'|'cleanup'; resources:string[]; completed:number; blocked:number;
  reclaimed:number; startedAt:number; refreshing:boolean;
}

function StorageCleanupProgress({activity}:{activity:CleanupActivity}){
  const heading=useRef<HTMLHeadingElement>(null)
  const [now,setNow]=useState(Date.now)
  useEffect(()=>{
    heading.current?.scrollIntoView({block:'center'})
    heading.current?.focus({preventScroll:true})
    const timer=setInterval(()=>setNow(Date.now()),1000)
    return()=>clearInterval(timer)
  },[])
  const seconds=Math.max(0,Math.floor((now-activity.startedAt)/1000))
  const elapsed=[Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60].map(n=>String(n).padStart(2,'0')).join(':')
  const preview=activity.mode==='preview'
  const total=activity.resources.length
  const current=activity.resources[activity.completed]
  return <section aria-label="Cleanup progress" className="panel space-y-3 border-blue-700/60 p-4">
    <header className="flex flex-wrap items-center justify-between gap-2">
      <h3 ref={heading} tabIndex={-1} className="font-semibold outline-none">{preview?'Verifying cleanup preview':'Cleaning up resources'}</h3>
      <span className="text-xs tabular-nums text-gray-400">Elapsed {elapsed}</span>
    </header>
    <div className="space-y-1.5">
      <div className="flex flex-wrap justify-between gap-2 text-sm" aria-live="polite">
        <span className="tabular-nums">{activity.completed} of {total} resources {preview?'checked':'reclaimed'}</span>
        {preview?activity.blocked>0&&<span className="text-amber-200">{activity.blocked} protected</span>:
          <span className="text-emerald-200 tabular-nums">{bytes(activity.reclaimed)} reclaimed</span>}
      </div>
      <progress aria-label={preview?'Resources checked':'Resources reclaimed'} max={total} value={activity.completed}
        className="block h-2 w-full overflow-hidden rounded-full accent-blue-500"/>
    </div>
    <div className="rounded-md border border-gray-700 bg-gray-900/40 p-3 space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2" aria-live="polite">
        <span className="min-w-0 break-words text-sm font-medium">{activity.refreshing?'Refreshing storage inventory':current??'Finalizing'}</span>
        <span className="text-xs text-blue-300">{activity.refreshing?'Checking updated storage':preview?'Verifying files and references':'Rechecking and removing files'}</span>
      </div>
      <div role="progressbar" aria-label="Current resource activity" className="h-1.5 overflow-hidden rounded-full bg-gray-700">
        <div className="h-full w-full rounded-full bg-blue-500/40 motion-safe:animate-pulse"/>
      </div>
    </div>
    <p className="text-xs text-gray-400">{preview?'No files are removed during preview.':'Only confirmed removals contribute to the completed count.'} The current request does not report file-level progress.</p>
  </section>
}

export function TrainerStoragePanel() {
  const path=useStore(store=>store.datasetPath)
  const [query]=useSearchParams()
  const [inventory, setInventory] = useState<TrainerStorageInventory | null>(null)
  const [modelInventory,setModelInventory]=useState<LakeInventory|null>(null)
  const [modelError,setModelError]=useState('')
  const [proposal, setProposal] = useState<TrainerReclamationPreview[] | null>(null)
  const [message, setMessage] = useState('')
  const [error,setError]=useState('')
  const [busy, setBusy] = useState(false)
  const [activity,setActivity]=useState<CleanupActivity|null>(null)
  const [filter, setFilter] = useState('datasets')
  const [datasetType,setDatasetType]=useState('')
  const [search,setSearch]=useState('')
  const [showHistorical,setShowHistorical]=useState(false)
  const [selected,setSelected]=useState<string[]>([])
  const [eligibleOnly,setEligibleOnly]=useState(false)
  const pending = useRef<AbortController | null>(null)
  const operation=useRef(false)
  const previewHeading=useRef<HTMLHeadingElement>(null)
  useEffect(()=>{
    if(proposal){
      previewHeading.current?.scrollIntoView({block:'start'})
      previewHeading.current?.focus({preventScroll:true})
    }
  },[proposal])

  async function load() {
    pending.current?.abort()
    const request = new AbortController()
    pending.current = request
    setBusy(true);setError('');setProposal(null);setSelected([]);setModelError('')
    try {
      const current = await api.getTrainerContext(request.signal)
      if(request.signal.aborted)return
      if(current.history_version===1){
        bindTrainerCache(path,current.project_scope,current.control_token)
        setInventory(peekTrainerDisplay<TrainerStorageInventory>(current.project_scope,'storage')??null)
        setModelInventory(peekTrainerDisplay<LakeInventory>(current.project_scope,'registry')??null)
      }
      // The registry capacity and file inventory are independent read paths.
      const readRegistry=async(signal:AbortSignal)=>{
        const value=await api.getModelLake(current,signal)
        if(value.scope!==current.project_scope)throw new Error('Project changed.')
        return value
      }
      void (current.history_version===1?readTrainerDisplay(current.project_scope,'registry',request.signal,readRegistry):
        readRegistry(request.signal)).then(result=>{
        if(!request.signal.aborted&&result.scope===current.project_scope)setModelInventory(result)
        else if(!request.signal.aborted)setModelError('Registered model capacity could not be verified.')
      }).catch(()=>{if(!request.signal.aborted)setModelError('Registered model capacity is unavailable.')})
      const readStorage=async(signal:AbortSignal)=>{
        const value=await api.getTrainerStorage(current,signal)
        if(value.project_scope!==current.project_scope)throw new Error('Project changed.')
        return value
      }
      const next=current.history_version===1?await readTrainerDisplay(current.project_scope,'storage',request.signal,readStorage):
        await readStorage(request.signal)
      if(!request.signal.aborted){
        if(next.project_scope!==current.project_scope)throw new Error('Project changed.')
        setInventory(next)
      }
    } catch {
      if (!request.signal.aborted) {setInventory(null);setError('Trainer storage inventory is unavailable.')}
    } finally {
      if (!request.signal.aborted) setBusy(false)
    }
  }
  useEffect(()=>{
    void load()
    return()=>pending.current?.abort()
  },[path])

  async function previewMany(resources:{kind:string;id:string}[]) {
    if(operation.current||busy||!inventory||!resources.length)return
    operation.current=true;setBusy(true);setMessage('');setProposal(null)
    const progress:CleanupActivity={mode:'preview',resources:resources.map(resource=>itemName(
      inventory.items.find(row=>row.kind===resource.kind&&row.id===resource.id),resource.kind)),
      completed:0,blocked:0,reclaimed:0,startedAt:Date.now(),refreshing:false}
    setActivity({...progress})
    try {
      const current = await api.getTrainerContext()
      if (current.project_scope !== inventory.project_scope) throw new Error('Project changed.')
      const reviewed:TrainerReclamationPreview[]=[]
      for(const resource of resources){
        if(!['snapshot','provider_publication','workspace'].includes(resource.kind))throw new Error('Resource unavailable.')
        const kind=resource.kind as TrainerReclamationKind
        const next=await api.previewTrainerReclamation(current,kind,resource.id)
        if(next.project_scope!==current.project_scope||next.resource_id!==resource.id||next.kind!==kind)
          throw new Error('Resource changed.')
        reviewed.push(next)
        progress.completed++
        if(!next.preview_token||next.blocking_reasons.length)progress.blocked++
        setActivity({...progress})
      }
      setProposal(reviewed)
    } catch {
      setMessage('Checked '+progress.completed+' of '+progress.resources.length+' resources. Cleanup preview could not verify '+(progress.resources[progress.completed]??'the entire selection')+'. Refresh and review the resources.')
    } finally {
      setActivity(null);operation.current=false;setBusy(false)
    }
  }

  async function confirm() {
    if (!proposal?.length||proposal.some(item=>!item.preview_token||item.blocking_reasons.length)||operation.current||busy) return
    operation.current=true;setBusy(true);setMessage('')
    const progress:CleanupActivity={mode:'cleanup',resources:proposal.map(item=>itemName(
      inventory?.items.find(row=>row.kind===item.kind&&row.id===item.resource_id),item.kind)),
      completed:0,blocked:0,reclaimed:0,startedAt:Date.now(),refreshing:false}
    setActivity({...progress})
    let count=0,reclaimed=0
    try {
      for(const item of proposal){
        const current=await api.getTrainerContext()
        if(current.project_scope!==item.project_scope)throw new Error('Project changed.')
        const result=await api.confirmTrainerReclamation(current,item)
        if(result.project_scope!==current.project_scope||result.resource_id!==item.resource_id||
          result.kind!==item.kind||result.state!=='reclaimed'||!Number.isSafeInteger(result.reclaimed_bytes)||result.reclaimed_bytes<0)
          throw new Error('Resource changed.')
        count++;reclaimed+=result.reclaimed_bytes
        progress.completed=count;progress.reclaimed=reclaimed
        setActivity({...progress})
      }
      setMessage(proposal.length===1?
        'Reclaimed '+bytes(reclaimed)+' from this '+resourceName(proposal[0].kind).toLowerCase()+'.':
        'Cleaned '+count+' of '+proposal.length+' selected datasets. '+bytes(reclaimed)+' reclaimed.')
    } catch {
      setMessage(proposal.length===1?'Cleanup could not be completed. Refresh and preview the current resource state.':
        'Cleaned '+count+' of '+proposal.length+' selected datasets ('+bytes(reclaimed)+'). Cleanup of '+(progress.resources[count]??'the remaining resources')+' could not be confirmed. Refresh and preview the remaining resources.')
    } finally {
      setProposal(null)
      setActivity({...progress,refreshing:true})
      await load()
      setActivity(null)
      operation.current=false
    }
  }

  function clearSelection(){setSelected([]);setProposal(null)}
  const items=inventory?.items??[]
  const eligible=items.filter(item=>item.reclaimable&&canPreview(item))
  const needle=search.trim().toLocaleLowerCase()
  const visible=items.filter(item=>(!filter||categories.find(category=>category.id===filter)?.kinds.some(kind=>kind===item.kind))&&
    (!datasetType||filter!=='datasets'||(datasetType==='snapshot'?item.kind==='snapshot'||item.kind==='snapshot_preparation':item.kind==='provider_publication'))&&
    (showHistorical||!isHistorical(item))&&(!eligibleOnly||eligible.includes(item))&&
    (!needle||[itemName(item),resourceName(item.kind),item.id,...(item.details?.experiment_names??[]),
      ...(item.references??[]).map(ref=>ref.name??'')].some(text=>text.toLocaleLowerCase().includes(needle))))
    .sort((a,b)=>Number(isHistorical(a))-Number(isHistorical(b))||
      (filter==='datasets'?newestDatasetFirst(a,b):0))
  const selectable=visible.filter(item=>(item.kind==='provider_publication'||item.kind==='snapshot')&&eligible.includes(item))
  const selectedItems=selectable.filter(item=>selected.includes(itemKey(item)))
  const reviewedBytes=proposal?.reduce((sum,item)=>sum+item.reclaimable_bytes,0)??0
  const reviewedReady=!!proposal?.length&&proposal.every(item=>item.preview_token&&!item.blocking_reasons.length)
  const capacity=modelInventory?.capacity
  return <section className="min-w-0 space-y-3" aria-label="Trainer storage">
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div><h2 className="text-xl font-semibold">Manage storage</h2>
        <p className="mt-1 text-sm text-gray-400">Review saved datasets and reclaim unused generated files. Original images and annotations are not affected.</p></div>
      <div className="flex items-center gap-3">
        {query.get('return')==='training'&&<Link to="/trainer?view=new&return=datasets" className="btn-secondary min-h-10 text-xs">Back to training setup</Link>}
        <TrainerRefreshButton disabled={busy} onRefresh={()=>{setMessage('');void load()}}/>
      </div>
    </header>
    {busy&&!activity&&<p role="status" className="text-sm text-gray-400">Checking Trainer storage...</p>}
    {error&&<p role="alert" className="text-sm text-amber-200">{error}</p>}
    {inventory&&<>
      <section className="panel px-4 py-3 space-y-1.5" aria-label="Storage overview">
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          <div><dt className="text-xs text-gray-400">Trainer storage used</dt>
            <dd className="mt-1 text-xl font-semibold tabular-nums">{bytes(resourceBytes(items))}</dd></div>
          <div><dt className="text-xs text-gray-400">Retained datasets</dt>
            <dd className="mt-1 text-xl font-semibold tabular-nums">{items.filter(item=>isDataset(item)&&item.state==='retained').length}</dd></div>
          <div><dt className="text-xs text-gray-400">Cleanup candidates</dt>
            <dd className="mt-1 text-xl font-semibold tabular-nums">{eligible.length}</dd></div>
        </dl>
        <details className="text-xs text-gray-400"><summary className="cursor-pointer">About storage sizes</summary>
          <p className="mt-1">Logical sizes count disjoint measured file roots, not filesystem allocation or free space. Nested checkpoints and journals are not added twice. Cleanup previews verify the actual amount available to reclaim.</p>
        </details>
      </section>
      <div className="flex flex-wrap gap-1 rounded-lg border border-gray-700 bg-gray-800 p-1" role="group" aria-label="Storage categories">
        {[...categories,{id:'',name:'All resources',kinds:[]}].map(category=>
          <button key={category.id} type="button" aria-pressed={filter===category.id} disabled={busy}
            onClick={()=>{setFilter(category.id);setDatasetType('');clearSelection()}}
            className={'min-h-9 rounded-md px-3 text-sm font-medium focus-visible:ring-2 focus-visible:ring-blue-400 '+(filter===category.id?'bg-blue-600 text-white':'text-gray-300 hover:bg-gray-700')}>
            {category.name}
          </button>)}
      </div>
    </>}
    {activity&&<StorageCleanupProgress activity={activity}/>}
    {message&&!activity&&<p role="status" className="panel p-3 text-sm">{message}</p>}
    {inventory&&<>
      {proposal&&!activity&&<section aria-label="Cleanup preview" className="panel space-y-3 border-amber-700/60 p-4">
        <h3 ref={previewHeading} tabIndex={-1} className="font-semibold outline-none">Review cleanup{proposal.length>1?' of '+proposal.length+' datasets':''}</h3>
        <p className="font-medium tabular-nums">{bytes(reviewedBytes)} of verified data available to reclaim.</p>
        <ul className="max-h-72 space-y-2 overflow-auto">
          {proposal.map(item=>{
            const resource=items.find(row=>row.kind===item.kind&&row.id===item.resource_id)
            return <li key={item.kind+item.resource_id} className="rounded-md border border-gray-700 p-3">
              <div className="flex flex-wrap justify-between gap-2 text-sm"><span className="font-medium break-words">{itemName(resource,item.kind)}</span><span className="tabular-nums">{bytes(item.reclaimable_bytes)}</span></div>
              {item.blocking_reasons.length>0&&<p className="mt-1 text-sm text-amber-200">{item.blocking_reasons.map(reasonName).join(' · ')}</p>}
              <details className="mt-2 text-xs text-gray-400"><summary className="cursor-pointer">Resource identity and references ({item.references.length})</summary>
                <p className="mt-1 break-all">{item.resource_id}</p>
                <ul className="mt-1 space-y-1">{item.references.map(reference=>
                  <li key={reference.kind+reference.id+reference.reason}>{reference.name??reference.kind} - {reasonName(reference.reason)} {reference.live?'(protected)':''}</li>)}</ul>
              </details>
            </li>
          })}
        </ul>
        <p className="text-xs text-gray-400">{proposal.length>1?'Each resource is independently reverified before removal. Cleanup stops if any resource has changed; completed removals are not rolled back.':'Only this verified resource is covered by the preview.'} Durable receipts and scientific history remain retained.</p>
        {!reviewedReady&&<p className="text-sm text-amber-200">Cleanup is blocked for this selection. Remove protected resources and preview again.</p>}
        <div className="flex flex-wrap gap-2">
          {reviewedReady&&<button type="button" className="btn-primary min-h-11 bg-red-800 hover:bg-red-700" disabled={busy} onClick={()=>void confirm()}>Confirm cleanup</button>}
          <button type="button" className="btn-secondary min-h-11" disabled={busy} onClick={()=>setProposal(null)}>Cancel preview</button>
        </div>
      </section>}
      <section className="panel min-w-0 space-y-2 p-3" aria-label="Storage resources">
        <h3 className="font-semibold">{filter==='datasets'?'Saved datasets':'Resources'} <span className="ml-1 text-sm font-normal text-gray-400">{visible.length}</span></h3>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
          {filter==='datasets'&&<label className="flex items-center gap-2">Type <select className="input w-auto max-w-full" value={datasetType} disabled={busy}
            onChange={event=>{setDatasetType(event.target.value);clearSelection()}}>
            <option value="">All datasets</option><option value="snapshot">Frozen snapshots</option><option value="prepared">Prepared training data</option>
          </select></label>}
          <label className="flex items-center gap-2"><input type="checkbox" checked={eligibleOnly} disabled={busy} onChange={event=>{setEligibleOnly(event.target.checked);clearSelection()}}/> Cleanup candidates only</label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={showHistorical} disabled={busy} onChange={event=>{setShowHistorical(event.target.checked);clearSelection()}}/> Show reclaimed records</label>
          {selectable.length>0&&<button type="button" className="btn-secondary min-h-9 text-xs" disabled={busy} onClick={()=>{setSelected(selectable.map(itemKey));setProposal(null)}}>Select all unused datasets</button>}
          <label className="ml-auto w-full sm:w-72"><span className="sr-only">Search storage resources</span>
            <input className="input w-full" placeholder="Search by name or experiment" value={search} disabled={busy} onChange={event=>{setSearch(event.target.value);clearSelection()}}/></label>
        </div>
        {selectable.length>0&&selectedItems.length>0&&<div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-gray-300">{selectedItems.length} selected</span>
            <button type="button" className="btn-secondary min-h-9 text-xs" disabled={busy} onClick={clearSelection}>Clear selection</button>
            <button type="button" className="btn-secondary min-h-9 border-red-800/70 text-xs text-red-300 sm:ml-auto" disabled={busy}
              onClick={()=>void previewMany(selectedItems)}>Preview cleanup of {selectedItems.length} selected {selectedItems.length===1?'dataset':'datasets'}</button>
        </div>}
        {!visible.length?<p className="py-5 text-sm text-gray-400">{items.length?'No resources match this filter.':'No Trainer storage objects recorded.'}</p>:
          <div className="min-w-0 overflow-x-auto"><table className="w-full min-w-[680px] text-left text-sm">
            <thead className="bg-gray-900 text-gray-400"><tr>
              {selectable.length>0&&<th scope="col" className="w-10 p-2"><span className="sr-only">Select dataset</span></th>}
              {['Resource','State','Logical size','Protection / cleanup','Action'].map(heading=><th key={heading} scope="col" className="p-2.5">{heading}</th>)}
            </tr></thead>
            <tbody>{visible.map(item=>{
              const detail=item.details
              const date=datasetDate(detail?.last_used_at||detail?.created_at)
              const liveRefs=(item.references??[]).filter(ref=>ref.live&&ref.name)
              const usage=[...new Set(liveRefs.map(ref=>ref.name))]
              return <tr key={itemKey(item)} className={'border-t border-gray-700 align-top '+(selected.includes(itemKey(item))?'bg-blue-950/25':'')}>
                {selectable.length>0&&<td className="p-2.5 pt-3.5">{selectable.includes(item)&&<input type="checkbox" aria-label={'Select '+itemName(item)} checked={selected.includes(itemKey(item))} disabled={busy}
                  onChange={event=>{setSelected(old=>event.target.checked?[...old,itemKey(item)]:old.filter(key=>key!==itemKey(item)));setProposal(null)}}/>}</td>}
                <th scope="row" className="min-w-44 max-w-sm p-2.5 font-normal">
                  <p className="font-medium break-words">{itemName(item)}</p>
                  <p className="mt-0.5 text-xs text-gray-400">{resourceName(item.kind)}{detail?.member_count!=null?' · '+detail.member_count.toLocaleString()+' images':''}{detail?.class_count!=null?' · '+detail.class_count+' classes':''}</p>
                  {detail?.train_count!=null&&detail?.validation_count!=null&&<p className="mt-0.5 text-xs text-gray-400">{detail.train_count} train / {detail.validation_count} validation</p>}
                  {date&&<p className="mt-0.5 text-xs text-gray-400">{date}</p>}
                  {detail?.experiment_names&&detail.experiment_names.length>1&&<p className="mt-0.5 text-xs text-gray-400 break-words">Also used by {detail.experiment_names.filter(name=>name!==detail.name).join(', ')}</p>}
                  {(item.kind==='workspace'||item.kind==='execution_workspace')&&<Link className="mt-1 block text-xs text-blue-300 underline" to={'/trainer?view=runs&run='+item.id}>Open run</Link>}
                  <details className="mt-1.5 max-w-64 text-xs text-gray-400"><summary className="cursor-pointer">Resource details</summary>
                    <dl className="mt-2 space-y-1">
                      <div className="break-all"><dt>ID</dt><dd>{item.id}</dd></div>
                      {detail?.snapshot_id&&<div className="break-all"><dt>Snapshot ID</dt><dd>{detail.snapshot_id}</dd></div>}
                      <div>Allocated - {bytes(item.allocated_bytes)}</div>
                      <div>Reserved - {bytes(item.reserved_bytes)}</div>
                      <div>Retained - {bytes(item.retained_bytes)}</div>
                      {item.files!=null&&<div>{item.files} files</div>}
                    </dl>
                    {!!item.references?.length&&<ul className="mt-2 space-y-1">{item.references.map(ref=><li key={ref.kind+ref.id+ref.reason} className="break-all">{ref.name??ref.kind} - {reasonName(ref.reason)} ({ref.id}){ref.live?' - protected':''}</li>)}</ul>}
                  </details>
                </th>
                <td className="p-2.5">{label(item.state)}</td>
                <td className="p-2.5 tabular-nums whitespace-nowrap">{bytes(item.logical_bytes)}</td>
                <td className="min-w-40 max-w-xs p-2.5">
                  {eligible.includes(item)?<span className="text-emerald-200">Eligible for cleanup preview</span>:
                    isHistorical(item)?<span className="text-gray-400">History retained</span>:
                      <span className="text-gray-300">{(item.blocking_reasons??[]).map(reasonName).join(' · ')||'Protected or unavailable'}</span>}
                  {!!usage.length&&<p className="mt-1 text-xs text-gray-400 break-words">Required by {usage.join(', ')}</p>}
                </td>
                <td className="p-2.5">{canPreview(item)&&<button type="button" className="btn-secondary min-h-10 text-xs whitespace-nowrap" disabled={busy}
                  onClick={()=>void previewMany([item])}>Preview cleanup</button>}</td>
              </tr>
            })}</tbody>
          </table></div>}
        {filter==='datasets'&&<details className="text-xs text-gray-400"><summary className="cursor-pointer">About dataset cleanup</summary><p className="mt-1">Frozen snapshots contain sealed copies of images and annotations. Prepared training data is a separate framework-ready copy. Remove dependent prepared data before reclaiming its snapshot. Original project files and historical records are preserved.</p></details>}
      </section>
      <details className="panel p-4 space-y-3">
        <summary className="cursor-pointer font-semibold">Storage limits and reservations</summary>
        {inventory.limits.local_dynamic_capacity?<div className="space-y-1">
          <p className="text-sm">Local research · {bytes(inventory.limits.local_available_bytes??0)} available after disk headroom</p>
          <p className="text-xs text-gray-400">Actual retained bytes and outstanding writes determine admission. Per-dataset limit {bytes(inventory.limits.local_publication_bytes??0)}; bounded metadata inventory ({inventory.limits.local_publication_count_limit} datasets, {inventory.limits.local_workspace_count_limit} workspaces).</p>
          <p className="text-xs text-gray-400">Restricted profiles retain their original {inventory.limits.provider_reservations}-dataset and {inventory.limits.workspace_slots}-workspace reservation limits.</p>
        </div>:<>
          <p className="text-sm">Prepared datasets · {inventory.limits.provider_reservations} reservations · {bytes(inventory.limits.provider_bytes)}</p>
          <p className="text-sm">Workspaces · {inventory.limits.workspace_slots} reservations · {bytes(inventory.limits.project_workspace_bytes)} per project</p>
        </>}
        {inventory.limits.workspace_bytes!=null&&<p className="text-sm">Per-workspace limit · {bytes(inventory.limits.workspace_bytes)}</p>}
        {inventory.limits.submissions!=null&&<p className="text-sm">Submission records · limit {inventory.limits.submissions}</p>}
      </details>
    </>}
    <details className="panel p-4 space-y-3">
      <summary className="cursor-pointer font-semibold">Model storage and capacity</summary>
      {capacity?<div className="space-y-2 text-sm text-gray-300">
        <p>{bytes(capacity.artifact_bytes)} of {bytes(capacity.limit_bytes)} · {modelInventory.versions.length} of {capacity.max_versions} versions</p>
        <p>Registry metadata · {bytes(capacity.registry_bytes)} used · {bytes(capacity.registry_bytes_remaining)} available</p>
        <p>Registry revisions · {modelInventory.revision} of {capacity.max_revisions} · {capacity.revisions_remaining} remaining</p>
        {capacity.pending_bytes>0&&<p>Pending checkpoint transfer · {bytes(capacity.pending_bytes)}</p>}
        {capacity.orphan_artifact_bytes>0&&<p>Unreferenced checkpoint allocation · {bytes(capacity.orphan_artifact_bytes)}</p>}
        <p className="text-xs text-gray-400">Registered artifacts remain protected by model custody and lifecycle history.</p>
      </div>:<p className="text-sm text-gray-400">{modelError||'Reading registered model capacity…'}</p>}
    </details>
  </section>
}
