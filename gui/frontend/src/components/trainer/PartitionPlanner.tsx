import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type TrainerCapabilities, type TrainerCandidate, type PartitionAnalysis,
  type PartitionCatalog, type PartitionReview, type PartitionRole, type PartitionSettings, type PartitionSummary } from '../../api/client'

export const defaultPartitionSettings: PartitionSettings = {
  schema_version:1,policy:'generate',method:'balanced',seed:42,validation_percent:10,test_percent:10,
  filename_prefix:false,separator:'_',prefix_tokens:1,continuity:false,numeric_gap:1,
  boundary_mae_ppm:250000,boundary_correlation_ppm:-100000,capture_metadata:true,
  capture_gap_seconds:30,gps_decimals:3,parent_folder:false,visual_similarity:true,morphology:true,
  dhash_distance:4,ahash_distance:6,similarity_mae_ppm:80000,
}
const emptyReview = (): PartitionReview => ({merges:[],dismissed:[],manual_groups:{},manual_roles:{}})
const roles: PartitionRole[]=['train','validation','test','excluded']
const roleLabel=(role:PartitionRole)=>({train:'Training',validation:'Validation',test:'Held-out test',excluded:'Excluded'})[role]
const isTestFolder=(path:string)=>path.toLowerCase().split('/').slice(0,-1).some(part=>['test','testing'].includes(part))
const messageOf=(issue:unknown)=>{
  const error=issue as {response?:{data?:{detail?:{message?:string;code?:string}}};message?:string}
  return error.response?.data?.detail?.message??error.response?.data?.detail?.code??error.message??'Partition operation could not be verified.'
}
const samePair=(a:string[],b:string[])=>a.length===2&&b.length===2&&a.every(id=>b.includes(id))
const canApproveTest=(row:TrainerCandidate)=>isTestFolder(row.normalized_rel_path)&&!row.eligible&&!!row.current_raw_identity&&
  ['requires_adoption','stale','awaiting_approval'].includes(row.state??'')&&
  ['empty','nonempty'].includes(row.annotation_mode??'')&&row.reason_code!=='review_required'

function PairImages({cap,analysis,pair,paths}:{cap:TrainerCapabilities;analysis:string;pair:string[];paths:Map<string,string>}) {
  const [images,setImages]=useState<string[]>([])
  const [error,setError]=useState('')
  useEffect(()=>{
    const controller=new AbortController()
    const urls:string[]=[]
    setImages([]);setError('')
    void Promise.all(pair.map(async id=>{
      const blob=await api.getTrainerPartitionPreview(cap,analysis,id,controller.signal)
      if(controller.signal.aborted)return ''
      const url=URL.createObjectURL(blob);urls.push(url);return url
    })).then(value=>{if(!controller.signal.aborted)setImages(value)}).catch(issue=>{if(!controller.signal.aborted)setError(messageOf(issue))})
    return ()=>{controller.abort();urls.forEach(url=>URL.revokeObjectURL(url))}
  },[cap.project_scope,analysis,pair.join(':')])
  return <div className="grid gap-2 sm:grid-cols-2">
    {pair.map((id,i)=><div key={id} className="text-xs space-y-1">
      {images[i]?<img src={images[i]} alt={paths.get(id)??id} className="w-full max-h-40 object-contain rounded bg-gray-950"/>:
        <div className="h-24 grid place-items-center text-gray-500">{error||'Loading frozen image...'}</div>}
      <p className="break-all">{paths.get(id)??id}</p>
    </div>)}
  </div>
}

export default function PartitionPlanner({cap,catalog,refreshCatalog,catalogError,rows,selectedIds,binding,
  snapshotId,disabled,complete,onUse,onBusyChange,onRefreshReadiness}:{cap:TrainerCapabilities;
  catalog:PartitionCatalog|null;refreshCatalog:()=>Promise<void>;catalogError:string;
  rows:TrainerCandidate[];selectedIds:string[];binding?:string;snapshotId?:string;
  disabled:boolean;complete:boolean;onUse:(plan:PartitionSummary)=>void;
  onBusyChange:(busy:boolean)=>void;onRefreshReadiness:()=>Promise<void>}) {
  const [open,setOpen]=useState(false)
  const [settings,setSettings]=useState(defaultPartitionSettings)
  const [population,setPopulation]=useState<'selected'|'all'|'snapshot'>('selected')
  const [includeTest,setIncludeTest]=useState(true)
  const [selectedPlan,setSelectedPlan]=useState('')
  const [sealed,setSealed]=useState('')
  const [analysis,setAnalysis]=useState<PartitionAnalysis|null>(null)
  const [review,setReview]=useState<PartitionReview>(emptyReview)
  const [dirty,setDirty]=useState(false)
  const [confirm,setConfirm]=useState(false)
  const [busy,setBusy]=useState(false)
  const [status,setStatus]=useState('')
  const [error,setError]=useState('')
  const [groupPage,setGroupPage]=useState(0)
  const [pairPage,setPairPage]=useState(0)
  const [activePair,setActivePair]=useState<string[]>([])
  const [manualNames,setManualNames]=useState<Record<string,string>>({})
  const [groupImport,setGroupImport]=useState('')
  const [confirmTest,setConfirmTest]=useState(false)
  const [confirmEmpty,setConfirmEmpty]=useState(false)
  const request=useRef<AbortController|null>(null)
  useEffect(()=>()=>{request.current?.abort();onBusyChange(false)},[cap.project_scope])
  const pathMap=useMemo(()=>new Map(analysis?.members.map(row=>[row.id,row.path])??[]),[analysis])
  const approved=rows.filter(row=>row.eligible===true)
  const selected=new Set(selectedIds)
  const candidates=approved.filter(row=>(population==='all'||selected.has(row.stable_image_id)||
    includeTest&&isTestFolder(row.normalized_rel_path))&&(includeTest||!isTestFolder(row.normalized_rel_path)))
  const testPending=rows.filter(canApproveTest)
  const chosen=catalog?.items.find(plan=>plan.partition_id===selectedPlan)
  const locked=busy||disabled
  const setOption=<K extends keyof PartitionSettings,>(key:K,value:PartitionSettings[K])=>{
    setSettings(old=>({...old,[key]:value}));setDirty(true);setConfirm(false)
  }
  const changed=()=>{setDirty(true);setConfirm(false)}
  function resetPopulation(){
    setSealed('');setAnalysis(null);setReview(emptyReview());setDirty(false);setConfirm(false);setStatus('');setActivePair([]);setManualNames({});setGroupImport('')
  }
  function begin(){
    request.current?.abort()
    const controller=new AbortController()
    request.current=controller;setBusy(true);onBusyChange(true);setError('');setConfirm(false)
    return controller.signal
  }
  function finish(signal:AbortSignal){
    if(!signal.aborted){setBusy(false);onBusyChange(false)}
  }
  async function analyze(reuse:boolean){
    const signal=begin()
    setDirty(true)
    try {
      let id=reuse?sealed:''
      if(!id){
        setReview(emptyReview())
        if(population==='snapshot'){
          if(!snapshotId)throw new Error('Choose a prepared population snapshot.')
          id=snapshotId
        }else{
          if(!binding||!complete||candidates.length<3)throw new Error('Complete the readiness scan and select at least three approved images.')
          setStatus(`Verifying and sealing ${candidates.length} approved images. Source files will not be moved.`)
          id=await api.prepareSelectedTrainerSnapshot(cap.project_scope,binding,candidates,600_000)
        }
        if(signal.aborted)return
        setSealed(id)
      }
      setStatus('Analyzing frozen image relationships and annotation distributions...')
      const result=await api.analyzeTrainerPartition(cap,id,settings,reuse?review:emptyReview(),signal)
      if(signal.aborted)return
      if(result.project_scope!==cap.project_scope||result.snapshot_id!==id)throw new Error('Partition analysis scope changed.')
      setAnalysis(result);setReview(result.review);setDirty(false);setConfirm(false);setGroupPage(0);setPairPage(0);setActivePair([])
      setStatus(result.reused_features?'Proposal updated using cached image features.':'Partition proposal ready for review.')
    }catch(issue){if(!signal.aborted){setError(messageOf(issue));setStatus('Analysis not confirmed. No new split was frozen.')}}
    finally{finish(signal)}
  }
  async function freeze(){
    if(!analysis||dirty||!confirm)return
    const signal=begin()
    try{
      setStatus('Publishing immutable training/validation and held-out snapshots...')
      const plan=await api.freezeTrainerPartition(cap,analysis.analysis_id,signal)
      if(signal.aborted)return
      await refreshCatalog()
      if(signal.aborted)return
      setSelectedPlan(plan.partition_id);setStatus('Frozen partition saved. Test membership is reserved for future training.')
      setAnalysis(null);setSealed('');setReview(emptyReview());setConfirm(false);setDirty(false)
      onUse(plan)
    }catch(issue){if(!signal.aborted){setError(messageOf(issue));setStatus('Freeze could not be confirmed. Refresh saved partitions before retrying.')}}
    finally{finish(signal)}
  }
  async function approveTest(){
    if(!binding||!confirmTest||testPending.some(row=>row.annotation_mode==='empty')&&!confirmEmpty)return
    const signal=begin()
    try{
      let done=0
      for(let offset=0;offset<testPending.length;offset+=20){
        const batch=testPending.slice(offset,offset+20)
        const result=await api.approveReviewedTrainerOutput(cap.project_scope,binding,batch,'held_out_evaluation')
        if(signal.aborted)return
        if(result.failed.length||result.items.length!==batch.length)throw new Error(result.failed[0]?.message??'Not all test approvals were verified.')
        const returned=new Set<string>()
        for(const row of result.items){
          const expected=batch.find(item=>item.stable_image_id===row.stable_image_id)
          if(!expected||returned.has(row.stable_image_id)||!row.eligible||row.approved_identity!==expected.current_raw_identity)
            throw new Error('Test annotation identity changed.')
          returned.add(row.stable_image_id)
        }
        done+=returned.size;setStatus(`${done}/${testPending.length} test approvals verified.`)
      }
      setConfirmTest(false);setConfirmEmpty(false);resetPopulation()
      await onRefreshReadiness()
      if(!signal.aborted)setStatus('Test annotations approved. Refresh readiness before analyzing the population.')
    }catch(issue){if(!signal.aborted){setError(messageOf(issue));await onRefreshReadiness()}}
    finally{finish(signal)}
  }
  function importGroups(){
    try{
      if(!analysis)throw new Error('Analyze a population first.')
      const entries:unknown=JSON.parse(groupImport)
      if(!entries||typeof entries!=='object'||Array.isArray(entries))throw new Error('Use a JSON object mapping relative image paths to group labels.')
      const ids=new Map(analysis.members.map(row=>[row.path,row.id]))
      const groups:Record<string,string>={}
      for(const [path,label] of Object.entries(entries)){
        const id=ids.get(path)
        if(!id||typeof label!=='string'||!label.trim()||label.trim().length>128)throw new Error('Unknown image path or invalid group label: '+path)
        groups[id]=label.trim()
      }
      setReview(old=>({...old,manual_groups:{...old.manual_groups,...groups}}))
      setManualNames({});setGroupImport('');setError('');changed()
    }catch(issue){setError(messageOf(issue))}
  }
  function reviewPair(pair:string[],merge:boolean){
    setReview(old=>({...old,merges:[...old.merges.filter(item=>!samePair(item,pair)),...(merge?[pair]:[])],
      dismissed:[...old.dismissed.filter(item=>!samePair(item,pair)),...(!merge?[pair]:[])]}))
    changed()
  }
  async function exportPlan(plan:PartitionSummary){
    const signal=begin()
    try{
      const data=await api.getTrainerPartitionManifest(cap,plan.partition_id,signal)
      if(signal.aborted)return
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))
      const link=document.createElement('a');link.href=url;link.download=`partition-${plan.partition_id.slice(0,12)}.json`;link.click()
      setTimeout(()=>URL.revokeObjectURL(url),1000)
    }catch(issue){if(!signal.aborted)setError(messageOf(issue))}
    finally{finish(signal)}
  }
  const valid=Number.isInteger(settings.seed)&&settings.seed>=0&&settings.seed<=2147483647&&
    Number.isInteger(settings.validation_percent)&&Number.isInteger(settings.test_percent)&&settings.validation_percent>=1&&
    settings.test_percent>=1&&settings.validation_percent+settings.test_percent<100&&
    settings.validation_percent<=49&&settings.test_percent<=49
  const pendingPairs=analysis?.screen.pairs.filter(pair=>!review.dismissed.some(item=>samePair(item,pair.members))&&
    !review.merges.some(item=>samePair(item,pair.members)))??[]
  const savedCounts=analysis?.proposal.counts
  const advancedNumbers:[keyof PartitionSettings,string,number,number][]=[
    ['prefix_tokens','Filename tokens',1,8],['numeric_gap','Maximum frame number gap',1,10000],
    ['boundary_mae_ppm','Continuity MAE (ppm)',1,1000000],
    ['boundary_correlation_ppm','Continuity correlation (ppm)',-1000000,1000000],
    ['capture_gap_seconds','Capture gap (seconds)',1,86400],['gps_decimals','GPS decimal places',0,6],
    ['dhash_distance','dHash candidate distance',0,8],['ahash_distance','aHash support distance',0,64],
    ['similarity_mae_ppm','Similarity MAE (ppm)',1,1000000]]
  return <section aria-label="Reusable dataset partitions" className="mt-4 rounded-md border border-blue-900/80 bg-gray-900/45 p-3 space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div><h4 className="font-semibold text-blue-300">Reusable train / validation / test split</h4>
        <p className="text-xs text-gray-400">Freeze an independent test population before training; reuse it across model runs.</p></div>
      <button type="button" className="btn-secondary text-sm" disabled={locked} onClick={()=>setOpen(!open)}>{open?'Close planner':'Open partition planner'}</button>
    </div>
    {!!catalog?.items.length&&<div className="flex flex-wrap items-end gap-2">
      <label className="text-xs flex-1 min-w-[15rem]">Frozen partitions
        <select className="input block w-full mt-1" value={selectedPlan} disabled={locked} onChange={event=>setSelectedPlan(event.target.value)}>
          <option value="">Choose saved partition</option>
          {catalog.items.map(plan=><option key={plan.partition_id} value={plan.partition_id}>
            {plan.partition_id.slice(0,10)} - {plan.counts.train}/{plan.counts.validation}/{plan.counts.test} images</option>)}
        </select>
      </label>
      <button type="button" className="btn-primary text-sm" disabled={locked||!chosen} onClick={()=>chosen&&onUse(chosen)}>Use frozen split</button>
      <button type="button" className="btn-secondary text-sm" disabled={locked||!chosen} onClick={()=>chosen&&void exportPlan(chosen)}>Export manifest</button>
    </div>}
    {catalogError&&<p role="alert" className="text-xs text-amber-300">{catalogError} <button type="button" className="underline" disabled={locked} onClick={()=>void refreshCatalog().catch(issue=>setError(messageOf(issue)))}>Retry</button></p>}
    {open&&<>
      <fieldset disabled={locked} className="grid gap-3 sm:grid-cols-2">
        <label className="text-xs">Population<select className="input mt-1 block w-full" value={population} onChange={event=>{setPopulation(event.target.value as typeof population);resetPopulation()}}>
          <option value="selected">Selected approved images</option><option value="all">All approved images</option><option value="snapshot" disabled={!snapshotId}>Prepared population snapshot</option>
        </select></label>
        <label className="text-xs">Partition policy<select className="input mt-1 block w-full" value={settings.policy} onChange={event=>setOption('policy',event.target.value as PartitionSettings['policy'])}>
          <option value="generate">Generate three-way split</option><option value="existing">Respect existing folders</option>
        </select></label>
        <label className="text-xs">Assignment method<select className="input mt-1 block w-full" value={settings.method} onChange={event=>setOption('method',event.target.value as PartitionSettings['method'])}>
          <option value="balanced">Group-aware balanced</option><option value="stratified">Class-stratified</option><option value="random">Seeded random (atomic groups)</option>
        </select></label>
        <label className="text-xs">Independent split seed<input className="input mt-1 block w-full" type="number" min={0} max={2147483647} step={1} value={Number.isFinite(settings.seed)?settings.seed:''} onChange={event=>setOption('seed',event.target.valueAsNumber)}/></label>
        <div className="grid grid-cols-3 gap-2 sm:col-span-2">
          <label className="text-xs">Training (%)<div className="input mt-1">{100-settings.validation_percent-settings.test_percent}</div></label>
          <label className="text-xs">Partition validation (%)<input className="input mt-1 w-full" type="number" min={1} max={49} step={1} value={Number.isFinite(settings.validation_percent)?settings.validation_percent:''} onChange={event=>setOption('validation_percent',event.target.valueAsNumber)}/></label>
          <label className="text-xs">Test (%)<input className="input mt-1 w-full" type="number" min={1} max={49} step={1} value={Number.isFinite(settings.test_percent)?settings.test_percent:''} onChange={event=>setOption('test_percent',event.target.valueAsNumber)}/></label>
        </div>
      </fieldset>
      {population!=='snapshot'&&<div className="space-y-2 text-xs">
        <label className="flex gap-2 items-center"><input type="checkbox" checked={includeTest} disabled={locked}
          onChange={event=>{setIncludeTest(event.target.checked);resetPopulation()}}/>Include approved existing test-folder images</label>
        <p className="text-gray-300">{candidates.length} approved images in proposed population. {complete?'':'Finish the readiness scan first.'}
          {rows.some(row=>!row.eligible)?' Unapproved or blocked images are not included.':''}</p>
        {!!testPending.length&&includeTest&&<details className="rounded border border-gray-700 p-2">
          <summary className="cursor-pointer">Approve {testPending.length} reviewed test-folder images</summary>
          <label className="block my-2"><input type="checkbox" className="mr-2" checked={confirmTest} disabled={locked} onChange={event=>setConfirmTest(event.target.checked)}/>I confirm these current saved test annotations are reviewed.</label>
          {testPending.some(row=>row.annotation_mode==='empty')&&<label className="block my-2"><input type="checkbox" className="mr-2" checked={confirmEmpty} disabled={locked} onChange={event=>setConfirmEmpty(event.target.checked)}/>Confirm the selected empty annotations contain no target.</label>}
          <button type="button" className="btn-secondary text-xs" disabled={locked||!complete||!binding||!confirmTest||testPending.some(row=>row.annotation_mode==='empty')&&!confirmEmpty} onClick={()=>void approveTest()}>Approve test annotations</button>
        </details>}
      </div>}
      <fieldset disabled={locked} className="space-y-2 border-t border-gray-700 pt-2">
        <legend className="text-sm font-semibold text-teal-300 pr-2">Grouping and balancing</legend>
        <p className="text-xs text-gray-400">Exact content duplicates are always kept atomic. Inferred groups and near-duplicate candidates require review.</p>
        <div className="grid sm:grid-cols-2 gap-2 text-sm">
          {([['capture_metadata','Capture date / GPS'],['filename_prefix','Filename prefix'],['continuity','Numeric sequence / visual continuity'],
            ['parent_folder','Parent directory groups'],['visual_similarity','Visual near-duplicate audit'],['morphology','Native mask morphology / foreground balance']] as const).map(([key,title])=>
            <label key={key} className="flex items-center gap-2"><input type="checkbox" checked={settings[key]} onChange={event=>setOption(key,event.target.checked)}/>{title}</label>)}
        </div>
        <details><summary className="cursor-pointer text-xs text-gray-300">Advanced grouping thresholds</summary>
          <div className="grid gap-2 sm:grid-cols-2 mt-2">
            <label className="text-xs">Filename separator<input className="input mt-1 w-full" value={settings.separator} maxLength={8} onChange={event=>setOption('separator',event.target.value)}/></label>
            {advancedNumbers.map(([key,title,min,max])=><label key={key} className="text-xs">{title}
              <input className="input mt-1 w-full" type="number" min={min} max={max} step={1} value={Number.isFinite(settings[key] as number)?settings[key] as number:''}
                onChange={event=>setOption(key,event.target.valueAsNumber)}/></label>)}
          </div>
          <p className="text-xs text-gray-400 mt-2">Thresholds are configurable screening heuristics. The dHash bucket search is not complete at distance 8; a capped audit may miss candidates.</p>
        </details>
      </fieldset>
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn-primary" disabled={locked||!valid||!!catalogError||
          (population==='snapshot'?!snapshotId:!binding||!complete||candidates.length<3)}
          onClick={()=>void analyze(false)}>Analyze dataset</button>
        {sealed&&<button type="button" className="btn-secondary" disabled={locked||!valid} onClick={()=>void analyze(true)}>Recalculate proposal</button>}
      </div>
      {sealed&&<p className="text-xs text-gray-400 break-all">Analyzed population snapshot: {sealed}. Recalculation reuses this snapshot, not mutable annotations.</p>}
      {analysis&&savedCounts&&<>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
          {roles.map(role=><div key={role} className="rounded border border-gray-700 p-2">
            <p className="text-xs text-gray-400">{roleLabel(role)}</p><p className="font-semibold text-lg tabular-nums">{savedCounts[role]}</p>
            {role!=='excluded'&&<p className="text-xs text-gray-500">Target {analysis.proposal.target_counts[role]}</p>}
          </div>)}
        </div>
        {dirty&&<p className="text-xs text-amber-300">Settings or review decisions changed. Recalculate before freezing.</p>}
        {!!analysis.proposal.warnings.length&&<div className="rounded border border-amber-800/70 bg-amber-950/20 p-2 text-xs text-amber-200 space-y-1">{analysis.proposal.warnings.map((warning,i)=><p key={i}>{warning}</p>)}</div>}
        <details><summary className="cursor-pointer text-sm">Balance diagnostics</summary>
          <div className="overflow-auto max-h-56 mt-2"><table className="w-full text-xs text-left">
            <thead className="sticky top-0 bg-gray-800"><tr><th>Characteristic</th><th>Train</th><th>Validation</th><th>Test</th></tr></thead>
            <tbody>{[...new Set(Object.values(analysis.proposal.distribution).flatMap(values=>Object.keys(values)))].sort().map(key=><tr key={key} className="border-t border-gray-700">
              <td className="py-1">{key.replace(/_/g,' ')}</td>{(['train','validation','test'] as const).map(role=><td key={role}>{(analysis.proposal.distribution[role][key]??0).toLocaleString()}</td>)}</tr>)}</tbody>
          </table></div>
        </details>
        <details><summary className="cursor-pointer text-sm font-medium">Import known parent / session / location groups</summary>
          <p className="text-xs text-gray-400 mt-1">Paste a JSON mapping from exact relative image paths in the analyzed population to shared group labels. These groups are treated as user-supplied evidence and merged with inferred groups.</p>
          <textarea aria-label="Group mapping JSON" className="input w-full mt-2 h-24 font-mono text-xs" disabled={locked} value={groupImport} onChange={event=>setGroupImport(event.target.value)} placeholder={'{"images/a.png":"session_1","images/b.png":"session_1"}'}/>
          <button type="button" className="btn-secondary text-xs mt-1" disabled={locked||!groupImport.trim()} onClick={importGroups}>Apply group mapping</button>
        </details>
        <details open><summary className="cursor-pointer text-sm font-medium">{analysis.proposal.groups.length} atomic groups - review membership</summary>
          <p className="text-xs text-gray-400 my-2">Assign an entire group, or give multiple groups the same manual label to keep them together. You cannot split an exact duplicate family.</p>
          <div className="space-y-2">
            {analysis.proposal.groups.slice(groupPage*15,(groupPage+1)*15).map(group=><div key={group.id} className="rounded border border-gray-700 p-2 text-xs space-y-2">
              <div className="flex flex-wrap gap-2 items-center">
                <span className="font-medium">{group.members.length} images</span><span className="text-gray-400">{roleLabel(group.role)}</span>
                <select aria-label={`Role for group ${group.id.slice(0,8)}`} className="input ml-auto" disabled={locked||group.evidence.includes('conflicting-exact-annotation-evidence')}
                  value={review.manual_roles[group.members[0]]??''} onChange={event=>{
                    setReview(old=>{const manual_roles={...old.manual_roles};group.members.forEach(id=>{if(event.target.value)manual_roles[id]=event.target.value as PartitionRole;else delete manual_roles[id]});return {...old,manual_roles}})
                    changed()
                  }}><option value="">Automatic assignment</option>{roles.map(role=><option value={role} key={role}>{roleLabel(role)}</option>)}</select>
              </div>
              <p className="text-gray-400 break-all">{group.evidence.join(' / ')||'Individual image; no recovered group evidence'}</p>
              <details><summary className="cursor-pointer">Member filenames</summary><div className="max-h-28 overflow-auto">{group.members.map(id=><p key={id} className="break-all">{pathMap.get(id)??id}</p>)}</div></details>
              <div className="flex gap-2">
                <input className="input flex-1 min-w-0" aria-label="Manual group name" maxLength={128} placeholder="Shared manual group label"
                  value={manualNames[group.id]??review.manual_groups[group.members[0]]??''} disabled={locked} onChange={event=>setManualNames(old=>({...old,[group.id]:event.target.value}))}/>
                <button type="button" className="btn-secondary text-xs" disabled={locked} onClick={()=>{
                  const name=(manualNames[group.id]??review.manual_groups[group.members[0]]??'').trim()
                  setReview(old=>{const manual_groups={...old.manual_groups};group.members.forEach(id=>{if(name)manual_groups[id]=name;else delete manual_groups[id]});return {...old,manual_groups}})
                  changed()
                }}>Apply group label</button>
              </div>
            </div>)}
          </div>
          <div className="flex items-center justify-between text-xs mt-2">
            <button type="button" className="btn-secondary" disabled={locked||groupPage===0} onClick={()=>setGroupPage(page=>page-1)}>Previous groups</button>
            <span>{groupPage+1} / {Math.max(1,Math.ceil(analysis.proposal.groups.length/15))}</span>
            <button type="button" className="btn-secondary" disabled={locked||(groupPage+1)*15>=analysis.proposal.groups.length} onClick={()=>setGroupPage(page=>page+1)}>Next groups</button>
          </div>
        </details>
        <details><summary className="cursor-pointer text-sm font-medium">Cross-split visual leakage audit</summary>
          <p className="text-xs text-gray-400 my-2">{analysis.screen.enabled?
            `${analysis.screen.high_count} high-similarity and ${analysis.screen.review_count} total candidate pairs. ${analysis.screen.comparisons.toLocaleString()} bucket comparisons; ${analysis.screen.complete_within_threshold?'complete at configured dHash distance':'bounded or incomplete screen'}. Retained ${analysis.screen.pairs.length} pairs for review.`:'Visual audit disabled. Acquisition-level leakage cannot be ruled out.'}</p>
          {analysis.screen.review_count>analysis.screen.pairs.length&&<p className="text-xs text-amber-300">Only the highest-ranked candidates are retained. The unreviewed remainder is not evidence of independence.</p>}
          {analysis.screen.pairs.slice(pairPage*8,(pairPage+1)*8).map(pair=><div key={pair.members.join(':')} className="border-t border-gray-700 py-2 text-xs space-y-2">
            <p className="break-all">{pathMap.get(pair.members[0])} / {pathMap.get(pair.members[1])}</p>
            <p className="text-gray-400">{pair.tier==='high'?'High similarity':'Review candidate'} - dHash {pair.dhash_distance}; aHash {pair.ahash_distance}; MAE {(pair.mae_ppm/1e6).toFixed(3)}
              {' - '}{review.merges.some(item=>samePair(item,pair.members))?'Merge pending':review.dismissed.some(item=>samePair(item,pair.members))?'Reviewed as unrelated':'Unreviewed'}</p>
            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn-secondary text-xs" disabled={locked} onClick={()=>setActivePair(old=>samePair(old,pair.members)?[]:pair.members)}>Compare images</button>
              <button type="button" className="btn-secondary text-xs" disabled={locked} onClick={()=>reviewPair(pair.members,true)}>Keep together</button>
              <button type="button" className="btn-secondary text-xs" disabled={locked} onClick={()=>reviewPair(pair.members,false)}>Not related</button>
            </div>
            {samePair(activePair,pair.members)&&<PairImages cap={cap} analysis={analysis.analysis_id} pair={pair.members} paths={pathMap}/>}
          </div>)}
          <div className="flex items-center justify-between text-xs mt-2">
            <button type="button" className="btn-secondary" disabled={locked||pairPage===0} onClick={()=>setPairPage(page=>page-1)}>Previous pairs</button>
            <span>{pairPage+1} / {Math.max(1,Math.ceil(analysis.screen.pairs.length/8))}</span>
            <button type="button" className="btn-secondary" disabled={locked||(pairPage+1)*8>=analysis.screen.pairs.length} onClick={()=>setPairPage(page=>page+1)}>Next pairs</button>
          </div>
        </details>
        <div className="rounded border border-gray-700 p-3 space-y-2">
          <p className="text-xs text-gray-400">Freezing retains the population and separate immutable training and test snapshots in managed storage. This permanently reserves assigned roles in this project; previously trained checkpoints are not retroactively made independent.</p>
          <label className="flex items-start gap-2 text-sm"><input type="checkbox" checked={confirm} disabled={locked||dirty} onChange={event=>setConfirm(event.target.checked)}/>
            I reviewed the groups, exclusions, {pendingPairs.length} retained unresolved candidates and audit limitations; freeze these exact assignments.</label>
          <button type="button" className="btn-primary" disabled={locked||dirty||!confirm} onClick={()=>void freeze()}>Freeze and use split</button>
        </div>
      </>}
    </>}
    {status&&<p role="status" className="text-xs text-blue-200">{status}</p>}
    {error&&<p role="alert" className="text-xs text-amber-300">{error}</p>}
  </section>
}
