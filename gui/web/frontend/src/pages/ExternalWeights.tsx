import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { type LakeDetails } from '../api/client'
import { api, modelLakeError, type AnnotationModel, type TensorCatalogEntry, type LakeInventory, type TrainerAuthority } from '../api/client'

type Props = {
  authority: TrainerAuthority
  inventory: LakeInventory
  disabled: boolean
  refresh: () => Promise<void>
}

export default function ExternalWeights({authority, inventory, disabled, refresh}: Props) {
  const [file,setFile] = useState<File>()
  const [graphMetadata,setGraphMetadata] = useState(true)
  const [name,setName] = useState('')
  const [error,setError] = useState('')
  const [status,setStatus] = useState('')
  const [busy,setBusy] = useState(false)
  const [sources,setSources] = useState<(AnnotationModel|TensorCatalogEntry)[]>([])
  const [conversion,setConversion]=useState('')
  const [target,setTarget]=useState('')
  const [labels,setLabels]=useState('')
  const [ack,setAck]=useState(false)
  const [models,setModels]=useState<string[]>([])
  const live = useRef<AbortController|null>(null)
  useEffect(()=>()=>live.current?.abort(),[])
  const [query] = useSearchParams()
  const requestedIntake = query.get('intake')
  const stored = inventory.intake ?? []
  const locked = busy || disabled || inventory.scope !== authority.project_scope

  function choose(value?: File) {
    setStatus('')
    setFile(undefined)
    setName('')
    setGraphMetadata(true)
    setError('')
    if (!value) return
    if (!/\.(safetensors|pt)$/i.test(value.name)) {
      setError('Choose a numeric SafeTensors file or a standard PyTorch ZIP checkpoint (.pt).')
    } else if (!value.size || value.size > 160*1024*1024) {
      setError('Choose a nonempty file up to 160 MiB.')
    } else {
      setFile(value)
      setName(value.name.replace(/\.(safetensors|pt)$/i,'').slice(0,120))
    }
  }

  async function beginConversion(id:string) {
    if(locked)return
    setConversion(id);setTarget('');setLabels('');setAck(false);setError('')
    try {
      const current=await api.getTrainerCapabilities()
      if(current.project_scope!==authority.project_scope)throw new Error('Project changed')
      setModels(current.models.filter(row=>row.checkpoint_supported).map(row=>row.resource))
    }catch(issue){setError(modelLakeError(issue))}
  }

  async function run(action:'stage'|'browse'|'transfer'|'verify'|'convert', source?:AnnotationModel|TensorCatalogEntry, id?:string) {
    if (locked || live.current) return
    const request = new AbortController()
    live.current = request
    setBusy(true)
    setError('')
    setStatus(action==='stage'?'Calculating SHA-256…':action==='browse'?'Checking projects…':'Verifying source…')
    try {
      if (action==='verify' && id) {
        await api.updateModelLake(authority,'/weights/'+id+'/verify',{revision:inventory.revision},request.signal)
        if (!request.signal.aborted) setStatus('Verified size and SHA-256 for '+id.slice(0,12)+'. Trainer checks execution compatibility separately.')
        return
      }
      if (action==='browse') {
        setSources([])
        const catalog = await api.getAnnotationCatalog(request.signal,true)
        if (catalog.destination_scope !== inventory.scope) throw new Error('Project changed')
        const rows = catalog.versions.filter(row=>row.source_scope !== inventory.scope &&
          row.status !== 'rejected' && row.verification !== 'artifact_invalid')
        const available=[...rows,...(catalog.weights??[]).filter(row=>row.source_scope!==inventory.scope)]
        setSources(available)
        setStatus(catalog.truncated || catalog.issues.length ? 'Some projects could not be checked.' :
          available.length ? '' : 'No other checkpoints found.')
        return
      }
      if (action==='stage' && file) {
        await api.stageWeights(authority,inventory.revision,name.trim(),file,request.signal,setStatus,graphMetadata)
      } else if(action==='convert'&&id&&ack&&target) {
        const ordered=labels.split(/\r?\n/).map(x=>x.trim()).filter(Boolean)
        if(!ordered.length||new Set(ordered).size!==ordered.length)throw new Error('Enter unique ordered class labels')
        await api.updateModelLake(authority,'/weights/'+id+'/convert',
          {revision:inventory.revision,model:target,labels:ordered,mapping_acknowledged:true},request.signal)
        setConversion('');setAck(false)
      } else if (source) {
        await api.updateModelLake(authority,'/transfer',{revision:inventory.revision,source_scope:source.source_scope,
          source_revision:source.revision,version_id:source.id,sha256:source.sha256},request.signal)
      } else return
      if (request.signal.aborted) return
      setStatus('Stored in this project. Trainer checks execution compatibility separately.')
      setSources([])
      await refresh()
    } catch (issue) {
      setStatus('')
      setError(request.signal.aborted?'Request stopped. Refresh to check whether storage completed.':modelLakeError(issue))
    } finally {
      live.current = null
      setBusy(false)
    }
  }

  return <details open={!!requestedIntake || undefined} className="mt-3 rounded-md border border-gray-700 bg-gray-900/50 text-sm">
    <summary className="cursor-pointer p-3 font-medium">External weights{stored.length ? ' · '+stored.length+' stored' : ''}</summary>
    <div className="space-y-3 px-3 pb-3">
      <p className="max-w-3xl text-gray-300">Store a YOLO SafeTensors file, an inert PyTorch ZIP checkpoint, or copy a registered checkpoint from another project.
        Convert object weights to numeric state before training. No serialized Python objects are executed. Select the matching graph and ordered classes explicitly; the native worker checks exact compatibility. Imported training history is unknown.</p>
      <p className="text-amber-200">Storing a copy upgrades the Model Lake registry for this project. Earlier versions cannot open it. Copies use retained storage and cannot be removed here.</p>
      <div className="flex flex-wrap items-end gap-3">
        <label className="min-w-0">Checkpoint file
          <input className="mt-1 block w-full max-w-xs text-sm" type="file" accept=".safetensors,.pt" disabled={locked}
            onChange={event=>choose(event.target.files?.[0])}/>
        </label>
        {file && <label className="min-w-0">Display name
          <input className="input mt-1 block w-full" value={name} maxLength={120} disabled={locked} onChange={event=>setName(event.target.value)}/>
        </label>}
        {file?.name.toLowerCase().endsWith('.safetensors')&&<label className="flex items-start gap-2"><input type="checkbox" checked={graphMetadata} disabled={locked} onChange={event=>setGraphMetadata(event.target.checked)}/>Require pinned graph metadata (uncheck to retain a legacy tensor file)</label>}
        <button className="btn-primary" disabled={locked || !file || !name.trim()} onClick={()=>void run('stage')}>Store weights</button>
        <button className="btn-secondary" disabled={locked} onClick={()=>void run('browse')}>Browse other projects</button>
        {busy && <button className="btn-secondary" onClick={()=>{live.current?.abort();setStatus('Stopping the request. Refresh before retrying.')}}>Stop waiting</button>}
      </div>
      {status && <p role="status">{status}</p>}
      {error && <p role="alert" className="text-red-300">{error}</p>}
      {sources.map(row=><div key={row.source_scope+row.id} className="flex flex-wrap items-center justify-between gap-2">
        <span className="break-all">{row.source_label} · {row.name || ('family' in row ? row.family+row.scale : 'Tensor weights')} · {'role' in row ? row.role : 'SafeTensors'} · {row.sha256}</span>
        <button className="btn-secondary" disabled={locked} onClick={()=>void run('transfer',row)}>Copy to this project</button>
      </div>)}
      {stored.map(row=><details key={row.id} open={requestedIntake===row.id || undefined} className="break-all border-t border-gray-700 pt-2">
        <summary className="cursor-pointer">{row.name || row.id.slice(0,12)} · {row.bytes.toLocaleString()} bytes · {row.kind==='converted_tensor'?'Converted':row.kind==='tensor_transfer'||row.kind==='transfer'?'Transferred':'Imported'}</summary>
        <button className="btn-secondary mt-2" disabled={locked} onClick={()=>void run('verify',undefined,row.id)}>Verify stored bytes</button>
        <p>{row.tensor_training?(row.graph_candidate?'Candidate graph: '+row.resource+'. Full native tensor-state checks are required.':'Layout matches a Trainer profile. Execution requires class, digest and full state checks.'):'Storage only until a compatible numeric conversion is available.'}</p>
        <p>Version · {row.id}</p><p>SHA-256 · {row.sha256}</p>
        {row.source_scope && <><p>Source project · {row.source_scope}</p><p>Source ancestry · {row.ancestry.join(' ← ')}</p></>}
        {(row.kind==='transfer'||row.kind==='object_import')&&<section className="space-y-2 break-normal">
          <button type="button" className="btn-secondary" disabled={locked} onClick={()=>void beginConversion(row.id)}>Convert to numeric weights</button>
          {conversion===row.id&&<div className="space-y-2 rounded border border-gray-600 p-3">
            <label>Exact model architecture<select className="input w-full" value={target} disabled={locked} onChange={event=>{setTarget(event.target.value);setAck(false)}}><option value="">Select graph</option>{models.map(model=><option key={model}>{model}</option>)}</select></label>
            <label>Ordered class labels (one per line)<textarea className="input w-full" value={labels} rows={4} disabled={locked} onChange={event=>{setLabels(event.target.value);setAck(false)}}/></label>
            <label className="flex items-start gap-2"><input type="checkbox" checked={ack} disabled={locked} onChange={event=>setAck(event.target.checked)}/>I confirm the selected architecture and exact class order. The original file is retained; numeric conversion does not prove model performance or upstream history.</label>
            <button type="button" className="btn-primary" disabled={locked||!target||!labels.trim()||!ack} onClick={()=>void run('convert',undefined,row.id)}>Convert checkpoint</button>
          </div>}
        </section>}
        {row.kind!=='transfer' && row.kind!=='object_import' && <IntakeEvidence key={row.id+':'+inventory.revision+':'+(requestedIntake===row.id?query.get('evaluation')??'':'')}
          authority={authority} id={row.id} revision={inventory.revision} disabled={locked} refresh={refresh}
          initialRun={requestedIntake===row.id?query.get('evaluation')??'':''}/>}
      </details>)}
    </div>
  </details>
}

function IntakeEvidence({authority,id,revision,disabled,refresh,initialRun}:{
  authority:TrainerAuthority; id:string; revision:number; disabled:boolean;
  refresh:()=>Promise<void>; initialRun:string
}) {
  const [opened,setOpened]=useState(!!initialRun)
  const [run,setRun]=useState(initialRun)
  const [entries,setEntries]=useState<LakeDetails['evaluations']>()
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const pending=useRef<AbortController|null>(null)
  useEffect(()=>{
    if(!opened || disabled)return
    const request=new AbortController()
    setEntries(undefined)
    setError('')
    api.getIntakeEvidence(authority,id,request.signal).then(result=>{
      if(!request.signal.aborted)setEntries(result)
    }).catch(issue=>{if(!request.signal.aborted)setError(modelLakeError(issue))})
    return ()=>request.abort()
  },[opened,disabled,authority.project_scope,authority.control_token,id,revision])
  useEffect(()=>()=>pending.current?.abort(),[])
  const attached=Object.values(entries??{}).some(entry=>entry.result.run_id===run)
  async function attach() {
    if(disabled || busy || pending.current || !entries || attached || !/^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/.test(run))return
    const request=new AbortController()
    pending.current=request
    setBusy(true);setError('')
    try {
      await api.updateModelLake(authority,'/weights/'+id+'/evidence',{revision,run_id:run},request.signal)
      if(!request.signal.aborted) {
        setEntries(await api.getIntakeEvidence(authority,id,request.signal))
        await refresh()
      }
    } catch(issue){if(!request.signal.aborted)setError(modelLakeError(issue))}
    finally{pending.current=null;if(!request.signal.aborted)setBusy(false)}
  }
  return <section className="mt-3 space-y-2 border-t border-gray-700 pt-3 break-normal">
    <button type="button" className="btn-secondary" aria-expanded={opened}
      onClick={()=>setOpened(!opened)}>{opened?'Hide evaluation evidence':'Show evaluation evidence'}</button>
    {opened && <>
      <p className="text-gray-300">Attach a completed evaluation of these exact imported weights. This preserves verified results without declaring a training history or scientific baseline.</p>
      {error && <p role="alert" className="text-red-300">{error}</p>}
      {!entries && !error && <p role="status">Reading retained evidence...</p>}
      {entries && <>
        <p>{Object.keys(entries).length} retained evaluations</p>
        <ul className="space-y-1">
          {Object.entries(entries).map(([key,entry])=><li key={key} className="break-all">
            <Link className="underline" to={`/trainer?view=results&run=${entry.result.run_id}`}>
              {entry.result.evaluation.dataset.replace(/_/g,' ')} - {entry.result.run_id.slice(0,12)}</Link>
          </li>)}
        </ul>
        <form className="flex flex-wrap gap-2 items-end" onSubmit={event=>{event.preventDefault();void attach()}}>
          <label className="grow">Imported evaluation run ID
            <input className="input block w-full" maxLength={32} value={run} onChange={event=>setRun(event.target.value.trim())}/>
          </label>
          <button className="btn-secondary" disabled={disabled||busy||attached||!/^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/.test(run)}>
            {busy?'Verifying...':attached?'Already attached':'Attach imported evaluation'}
          </button>
        </form>
      </>}
    </>}
  </section>
}
