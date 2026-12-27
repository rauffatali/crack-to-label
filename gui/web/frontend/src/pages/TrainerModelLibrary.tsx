import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ExternalWeights from './ExternalWeights'
import { Link } from 'react-router-dom'
import axios from 'axios'
import { api, modelLakeError, type LakeInventory, type LakeVersion, type TrainerLibraryRun,
  type TrainerLibraryCheckpoint, type TrainerLibraryPage, type TrainerScores, type TrainerTestComparisonRow, type TrainerContext } from '../api/client'
import {peekTrainerDisplay,saveTrainerDisplay,readTrainerDisplay,trainerGeneration,peekTrainerUi,saveTrainerUi,useTrainerReadCache} from '../api/trainerReadCache'
import {useStore} from '../store'
import { ModelLibraryCard, TrainerRefreshButton } from '../components/trainer/TrainerPresentation'
import TrainerTestComparison, { formatScore, matchesTestCheckpoint, newestTests, scoreColumns, ScoreHeading } from './TrainerTestComparison'
import type { ResultEvaluationSeed } from './TrainerRunResults'
import {useEvaluationCompletion} from '../components/trainer/useEvaluationCompletion'

type LibraryEntry = {key:string; run?:TrainerLibraryRun; checkpoint?:TrainerLibraryCheckpoint; version?:LakeVersion}
export type RegisteredTestSeed = ResultEvaluationSeed & {versionId:string; checkpointSha256:string}
const identity=(runId:string,role:string,sha:string)=>`${runId}:${role}:${sha}`
const displayModel=(run:TrainerLibraryRun)=>`${run.model.model_family.toUpperCase()}${run.model.model_scale}`
const readable=(value:string)=>value.replace(/_/g,' ')
const date=(value:string)=>new Date(value).toLocaleDateString()
const short=(value:string)=>value.slice(0,12)

type LibraryGroup = {key:string; run?:TrainerLibraryRun; entries:LibraryEntry[]}
const entryRole=(entry:LibraryEntry)=>entry.checkpoint?.role??entry.version?.role
const entryHash=(entry:LibraryEntry)=>entry.checkpoint?.sha256??entry.version?.sha256
const entryModel=(entry:LibraryEntry)=>entry.run?displayModel(entry.run):`${entry.version!.family.toUpperCase()}${entry.version!.scale}`
const roleOrder:Record<string,number>={best:0,last:1,checkpoint:2}
const roleLabel=(entry:LibraryEntry)=>entryRole(entry)==='best'?'Best checkpoint':entryRole(entry)==='last'?'Last checkpoint':'Historical checkpoint'

function groupEntries(runs:TrainerLibraryRun[],versions:LakeVersion[]):LibraryGroup[]{
  const groups=new Map<string,LibraryGroup>()
  const get=(id:string)=>{
    let group=groups.get(id)
    if(!group){group={key:id,entries:[]};groups.set(id,group)}
    return group
  }
  for(const run of runs){
    const group=get(run.run_id)
    group.run=run
    for(const checkpoint of run.checkpoints){
      group.entries.push({key:identity(run.run_id,checkpoint.role,checkpoint.sha256),run,checkpoint})
    }
  }
  for(const version of versions){
    const group=get(version.run_id)
    const key=identity(version.run_id,version.role,version.sha256)
    const matching=group.entries.find(entry=>entry.key===key)
    if(matching)matching.version=version
    else group.entries.push({key,version})
  }
  for(const group of groups.values()){
    // An unavailable source is still discoverable, but a registered copy
    // must not create another card or borrow metrics from a different hash.
    if(!group.entries.length)group.entries.push({key:group.key,run:group.run})
    group.entries.sort((a,b)=>
      (roleOrder[entryRole(a)??'']??3)-(roleOrder[entryRole(b)??'']??3)||
      Number(!!b.checkpoint)-Number(!!a.checkpoint)||a.key.localeCompare(b.key))
  }
  const timestamp=(group:LibraryGroup)=>group.run?Date.parse(group.run.finished_at):
    Math.max(...group.entries.map(entry=>Date.parse(entry.version!.created_at)))
  return [...groups.values()].sort((a,b)=>timestamp(b)-timestamp(a)||a.key.localeCompare(b.key))
}

function groupName(group:LibraryGroup){
  return group.run?.experiment_name||`${group.run?displayModel(group.run):entryModel(group.entries[0])} · ${short(group.key)}`
}

function CheckpointSelector({entries,total,entry,onSelect}:{entries:LibraryEntry[];total:number;entry:LibraryEntry;onSelect:(key:string)=>void}){
  if(total<2)return null
  return <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
    <span className="text-xs font-medium text-gray-400">Checkpoint</span>
    <div role="group" aria-label="Checkpoint" className="inline-flex min-w-0 max-w-full flex-wrap gap-0.5 rounded-md border border-gray-700 bg-gray-950/40 p-0.5">
      {entries.map(option=>{
        const current=option.key===entry.key
        const duplicateRole=entries.some(other=>other.key!==option.key&&entryRole(other)===entryRole(option))
        const role=entryRole(option)
        const label=role==='best'?'Best':role==='last'?'Last':'Historical'
        const hash=duplicateRole?` · ${short(entryHash(option)??'')}`:''
        const registered=option.version?[option.version.name,option.version.status].filter(Boolean).join(' · '):''
        return <button key={option.key} type="button" aria-pressed={current}
          aria-label={roleLabel(option)+hash+(registered?` · ${registered}`:'')}
          className={`min-h-8 min-w-16 max-w-full rounded px-3 py-1 text-xs font-medium text-center focus-visible:ring-2 focus-visible:ring-blue-400 ${current?'bg-blue-600 text-white':'text-gray-300 hover:bg-gray-800'}`}
          onClick={()=>onSelect(option.key)}>
          <span>{label}{hash}</span>
        </button>
      })}
    </div>
    {entries.length<total&&<span className="text-xs text-gray-400">{entries.length} of {total} match filters</span>}
  </div>
}

type CheckpointScores={box:TrainerScores|null;mask:TrainerScores|null}

function CheckpointMetrics({task,validation,test,validationSource}:{task:string;validation:CheckpointScores|null|undefined;test?:CheckpointScores;validationSource:string}){
  const columns=scoreColumns(task)
  const results=[{label:'Val results',scores:validation,source:validationSource},
    ...(test?[{label:'Test results',scores:test,source:'Held-out test evaluation'}]:[])]
  return <div className="col-span-full min-w-0 overflow-x-auto">
    <table aria-label="Checkpoint metrics" className="w-full min-w-max text-xs">
      <thead><tr><th scope="col" aria-label="Result set"/>
        {columns.map(column=><th key={column.key} scope="col" className="whitespace-nowrap px-1 text-right font-medium text-gray-400">
          <ScoreHeading label={column.label} subscript={column.subscript}/>
        </th>)}
      </tr></thead>
      <tbody>{results.map(row=><tr key={row.label}>
        <th scope="row" title={row.source} className="whitespace-nowrap pr-2 text-left font-medium text-gray-300">{row.label}</th>
        {columns.map(column=><td key={column.key} className="px-1 text-right text-xs leading-4 font-semibold tabular-nums">{formatScore(row.scores?.[column.kind]?.[column.field])}</td>)}
      </tr>)}</tbody>
    </table>
  </div>
}

function LibraryCard({experiment,entries,scope,inventory,selected,openVersion,group,groupSample,tests,validations,more,loading}: {
  experiment:LibraryGroup;entries:LibraryEntry[];scope:string;inventory:LakeInventory|null;selected?:string;
  openVersion:(id:string,purpose?:'details'|'annotation')=>void
  group:string;groupSample?:TrainerTestComparisonRow;tests:TrainerTestComparisonRow[];validations:TrainerTestComparisonRow[];more:boolean;loading:boolean
}){
  const path=useStore(store=>store.datasetPath)
  const choiceKey='checkpoint:'+experiment.key
  const [preferred,setPreferred]=useState(()=>peekTrainerUi<string>(path,choiceKey)??'')
  const choose=(key:string)=>{setPreferred(key);saveTrainerUi(scope,choiceKey,key)}
  const entry=(selected?entries.find(option=>option.version?.id===selected):undefined)??
    entries.find(option=>option.key===preferred)??entries[0]
  const {run,checkpoint,version}=entry
  const source=experiment.run
  const runId=experiment.key
  const role=entryRole(entry)
  const sha=entryHash(entry)
  const task=run?.task??version!.task
  const model=entryModel(entry)
  const name=groupName(experiment)
  const displayRole=role==='checkpoint'?'historical checkpoint':role
  // A card describes its own checkpoint; the selected comparison group
  // restricts cross-model comparisons, not discovery of retained evidence.
  const matched=newestTests(tests.filter(test=>matchesTestCheckpoint(test,runId,role,sha,source?.output_sha256)))
  const latest=matched[0]
  const validation=newestTests(validations.filter(row=>row.dataset==='training_validation'&&
    matchesTestCheckpoint(row,runId,role,sha,source?.output_sha256)))[0]
  const otherGroup=!!latest&&latest.comparison_group!==group
  const conflict=!version&&inventory?.versions.some(item=>item.run_id===runId&&item.role===role&&item.sha256!==sha)
  const available=!!checkpoint&&!checkpoint.availability&&!run?.workspace_state&&run?.result_kind==='training'&&!conflict
  const canEvaluate=version?version.status!=='rejected':available
  const sample=groupSample?.task===task?groupSample:undefined
  const seed:ResultEvaluationSeed={scope,runId,snapshot:sample?.snapshot_id,settings:sample?.settings,task:sample?.task}
  const registeredSeed:RegisteredTestSeed|undefined=version?{...seed,versionId:version.id,checkpointSha256:version.sha256}:undefined
  const resultsUrl=`/trainer?view=results&run=${runId}`
  const status=version?.status??(run?.result_kind==='pending'?'Results pending':run?.result_kind==='unavailable'?'Results unavailable':role==='checkpoint'?'Historical':
    !checkpoint?'Checkpoint unavailable':!available?'Retained record':inventory?'Not registered':'Registration unknown')
  const statusClass=version?.status==='active'?'border-green-700/60 bg-green-950/30 text-green-200':
    version?.status==='candidate'?'border-blue-700/60 bg-blue-950/30 text-blue-200':
      run?.result_kind==='unavailable'||conflict?'border-amber-700/60 bg-amber-950/30 text-amber-200':'border-gray-600 bg-gray-800 text-gray-300'
  const val=validation??checkpoint?.validation??version?.recorded_validation
  const recordedValidation=run?.verification==='recorded'||(!checkpoint?.validation&&!!version?.recorded_validation)
  const phaseEpoch=checkpoint?.epoch??version?.epoch
  const epoch=phaseEpoch==null?phaseEpoch:phaseEpoch+(source?.continuation?.source_epoch??0)
  const offset=source?.continuation?.source_epoch??0
  const canResume=!!source?.resume_state&&!source.resume_state.availability&&!source.workspace_state&&source.resume_state.epoch<500
  return <ModelLibraryCard ariaLabel={name} name={name}
    metadata={<>{model} · {readable(task)}{source&&` · ${source.completed_epochs+offset}/${source.total_epochs+offset} ${offset?'cumulative ':''}epochs`}</>}
    selector={<CheckpointSelector entries={entries} total={experiment.entries.length} entry={entry} onSelect={choose}/>}
    status={status} statusClass={statusClass} expanded={version?.id===selected&&!!version}
    onToggle={version?()=>openVersion(version.id):undefined}
    footer={<>{experiment.entries.length<2&&<>{displayRole??'Training run'} · </>}{epoch!=null&&`Epoch ${epoch} · `}{date(source?.finished_at??version!.created_at)}</>}
    note={<>
      {version&&version.name&&<p className="text-xs text-gray-300">Registered as {version.name}</p>}
      {run?.verification==='recorded'?<p className="text-xs text-gray-400">Recorded output · checkpoint bytes verified before use.</p>:
        recordedValidation&&<p className="text-xs text-gray-400">Validation scores recorded at registration. Inspect details to verify the current registered copy.</p>}
      {source?.result_kind==='pending'&&<p role="status" className="text-xs text-gray-400">Completed run · building result summary.</p>}
      {version&&inventory?.runtime.version_id===version.id&&<p className="text-xs text-sky-300">{inventory.runtime.preview?'Preview loaded':'Loaded for annotation'}</p>}
      {version&&inventory?.baseline?.version_id===version.id&&<p className="text-xs text-emerald-200">Scientific baseline</p>}
      {version?.compatibility_error&&<p className="text-xs text-amber-300">Annotation unavailable · {readable(version.compatibility_error)}</p>}
      {conflict&&<p className="text-xs text-amber-300">Registered identity differs. Inspect the retained results before using this checkpoint.</p>}
      {source?.result_kind==='unavailable'&&<p className="text-xs text-amber-300">Training completed, but retained outputs could not be verified.</p>}
      {source?.workspace_state&&<p className="text-xs text-amber-200">Workspace {source.workspace_state}.{version?' Registered copy is checked in details.':''}</p>}
      {source?.artifact_cleanup_state&&<p className="text-xs text-gray-400">{source.artifact_cleanup_state==='cleared'?'Redundant artifacts cleared. Checkpoints retained.':'Artifact cleanup interrupted. Preview remaining files in Training runs.'}</p>}
      {validation&&<p className="text-xs text-gray-400">Separate checkpoint validation · {validation.images} images · {date(validation.created_at)}{' · '}
        <Link aria-label="View validation evidence" className="font-medium text-blue-300 underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-blue-400" to={`/trainer?view=results&run=${validation.evaluation_run_id}`}>View</Link></p>}
      {latest?<p className="text-xs text-gray-400">{latest.verification==='recorded'?'Latest recorded evaluation':'Latest evaluation'} · {latest.images} images · {date(latest.created_at)}{matched.length>1?` · ${matched.length} evaluations`:''}{' · '}
        <Link aria-label="View test evidence" className="font-medium text-blue-300 underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-blue-400" to={`/trainer?view=results&run=${latest.evaluation_run_id}`}>View</Link>
        {otherGroup&&<span className="block text-amber-200">Other test group — not compared in the selected group.</span>}</p>:
        <p className="text-xs text-gray-400">{loading?'Reading verified test results…':
          more?'No verified test result loaded.':'No verified test result.'}</p>}
      {latest?.classes.length===1&&<p className="text-xs text-gray-400">{latest.classes[0].label} · Dice {formatScore(latest.classes[0].foreground_positive.mean_dice)} · clDice {formatScore(latest.classes[0].shape?.cldice.mean)} · HD95 {formatScore(latest.classes[0].shape?.hd95_pixels.mean)} px</p>}
    </>}
    actions={<>
      <Link className="btn-secondary min-h-8 px-2.5 py-1 text-xs" to={resultsUrl}>View results</Link>
      {canEvaluate&&(version?
        <Link className="btn-secondary min-h-8 px-2.5 py-1 text-xs" to={`/trainer?view=models&version=${version.id}&test=1`} state={{trainerRegisteredTestSeed:registeredSeed}}>Evaluate on test set</Link>:
        <Link className="btn-secondary min-h-8 px-2.5 py-1 text-xs" to={`${resultsUrl}&section=evaluation&dataset=independent_test&checkpoint=${role}`}
          state={{trainerResultSeed:seed}}>Evaluate on test set</Link>)}
      {version && version.status !== 'rejected' && !version.compatibility_error &&
        <Link className="btn-secondary min-h-8 px-2.5 py-1 text-xs" to="/annotate"
          state={{annotationModel: scope + ':' + version.id}}>Open in Annotator</Link>}
      {canResume&&
        <Link className="btn-secondary min-h-8 px-2.5 py-1 text-xs" to={`/trainer?view=new&resume=${runId}`}>Resume training</Link>}
      {version&&inventory&&version.status!=='rejected'&&!version.compatibility_error&&
        <Link className="btn-secondary min-h-8 px-2.5 py-1 text-xs" to={`/trainer?view=new&parent=${version.id}`}>{canResume?'Start from weights':'Train from checkpoint'}</Link>}
      {version&&version.status!=='rejected'&&!version.compatibility_error&&
        <button type="button" className="btn-primary min-h-8 px-2.5 py-1 text-xs" aria-haspopup="dialog" onClick={()=>openVersion(version.id,'annotation')}>Use for annotation</button>}
      {!version&&available&&inventory&&<Link className="btn-primary min-h-8 px-2.5 py-1 text-xs" to={`${resultsUrl}&section=checkpoints&checkpoint=${role}&annotation=1`}>Use for annotation</Link>}
    </>}>
    <CheckpointMetrics task={task} validation={val} test={latest} validationSource={validation?'Separate checkpoint validation':recordedValidation?'Recorded training validation':'Training validation'}/>
  </ModelLibraryCard>
}

const emptyPage=(scope:string):TrainerLibraryPage=>({project_scope:scope,items:[],test_results:[],unavailable_tests:[],next_after_run_id:null})
type LibraryDisplay={page:TrainerLibraryPage;pages:number}
type LibraryUi={filter:string;search:string;selectedGroup:string}
function mergePage(old:TrainerLibraryPage|null,data:TrainerLibraryPage):TrainerLibraryPage{
  return old?{...data,
    items:[...new Map([...old.items,...data.items].map(row=>[row.run_id,row])).values()],
    test_results:[...new Map([...old.test_results,...data.test_results].map(row=>[row.evaluation_run_id,row])).values()],
    validation_results:[...new Map([...(old.validation_results??[]),...(data.validation_results??[])].map(row=>[row.evaluation_run_id,row])).values()],
    unavailable_tests:[...new Map([...old.unavailable_tests,...data.unavailable_tests].map(row=>[row.evaluation_run_id,row])).values()],
    evaluation_pending:old.evaluation_pending||data.evaluation_pending,
  }:data
}
export default function TrainerModelLibrary({scope,authority,inventory,refreshRegistry,registryBusy,registryFresh,selected,openVersion,refreshToken}:{
  scope:string;authority:TrainerContext;inventory:LakeInventory|null;refreshRegistry:()=>Promise<void>;registryBusy:boolean;registryFresh:boolean;selected?:string;
  openVersion:(id:string,purpose?:'details'|'annotation')=>void;refreshToken:number
}){
  const path=useStore(store=>store.datasetPath)
  const initial=useRef(authority.history_version===1?peekTrainerDisplay<LibraryDisplay>(scope,'library-view'):undefined).current
  const ui=useRef(peekTrainerUi<LibraryUi>(path,'library-ui')).current
  const [page,setPage]=useState<TrainerLibraryPage|null>(initial?.page??null)
  const pages=useRef(initial?.pages??1)
  const pageRef=useRef(page)
  const [busy,setBusy]=useState(false)
  const [fresh,setFresh]=useState(!initial)
  const [error,setError]=useState('')
  const [filter,setFilter]=useState(ui?.filter??'')
  const [search,setSearch]=useState(ui?.search??'')
  const [selectedGroup,setSelectedGroup]=useState(ui?.selectedGroup??'')
  const request=useRef<AbortController|null>(null)
  const cacheGeneration=useTrainerReadCache(store=>store.generation)
  const load=useCallback(async(cursor:string|null)=>{
    request.current?.abort()
    const controller=new AbortController()
    request.current=controller
    setBusy(true);setError('');setFresh(false)
    const generation=trainerGeneration()
    try{
      const wanted=cursor?1:pages.current
      let combined=cursor?pageRef.current:null
      let next=cursor
      let loadedPages=0
      const publish=(value:TrainerLibraryPage,count:number)=>{
        if(controller.signal.aborted||generation!==trainerGeneration())return
        pageRef.current=value;setPage(value)
        if(authority.history_version===1)saveTrainerDisplay(scope,'library-view',{page:value,pages:count},generation)
      }
      const cached=!!pageRef.current
      for(let i=0;i<wanted;i++){
        const key='library-page:'+(next??'first')
        const fetch=(backfill:boolean)=>authority.history_version===1?
          readTrainerDisplay(scope,key+':'+backfill,controller.signal,signal=>api.getTrainerModelLibrary(scope,next,signal,authority,backfill)):
          api.getTrainerModelLibrary(scope,next,controller.signal,authority,backfill)
        let data=await fetch(false)
        if(controller.signal.aborted||generation!==trainerGeneration())return
        const base=combined
        loadedPages++
        combined=mergePage(base,data)
        if(!cached||cursor)publish(combined,cursor?pages.current+1:loadedPages)
        if(data.pending_summaries){
          data=await fetch(true)
          if(controller.signal.aborted||generation!==trainerGeneration())return
          combined=mergePage(base,data)
        }
        next=data.next_after_run_id
        if(!next)break
      }
      if(combined){
        pages.current=cursor?pages.current+1:loadedPages
        publish(combined,pages.current);setFresh(true)
      }
    }catch(issue){
      if(controller.signal.aborted||generation!==trainerGeneration())return
      if(!cursor&&axios.isAxiosError(issue)&&issue.response?.status===404&&issue.response.data?.detail?.code==='run_not_found')
        {pageRef.current=emptyPage(scope);setPage(pageRef.current);setFresh(true)}
      else {setFresh(false);setError(modelLakeError(issue))}
    }finally{if(!controller.signal.aborted)setBusy(false)}
  },[scope,authority])
  useEffect(()=>{void load(null);return()=>request.current?.abort()},[load,refreshToken,cacheGeneration])
  const refreshResults=useCallback(()=>void load(null),[load])
  const {activity,statusError}=useEvaluationCompletion(authority,!!page?.evaluation_pending,busy,refreshResults)
  useEffect(()=>{saveTrainerUi(scope,'library-ui',{filter,search,selectedGroup})},[scope,filter,search,selectedGroup])
  const experiments=useMemo(()=>groupEntries(page?.items??[],inventory?.versions??[]),[page,inventory?.versions])
  const knownRuns=useMemo(()=>new Map((page?.items??[]).map(run=>[run.run_id,run])),[page])
  // A verified evaluation can outlive its source workspace. If a verified
  // source is present, however, do not associate a mismatched checkpoint.
  const tests=useMemo(()=>(page?.test_results??[]).filter(row=>{
    const source=knownRuns.get(row.source_run_id)
    return row.dataset!=='training_validation'&&(!source||source.result_kind!=='training'||source.checkpoints.some(cp=>
      matchesTestCheckpoint(row,source.run_id,cp.role,cp.sha256,source.output_sha256)))
  }),[page,knownRuns])
  const excluded=(page?.unavailable_tests.length??0)+(page?.test_results.length??0)-tests.length
  const group=tests.some(row=>row.comparison_group===selectedGroup)?selectedGroup:tests[0]?.comparison_group??''
  const groupSample=tests.find(row=>row.comparison_group===group)
  const visible=experiments.flatMap(experiment=>{
    const entries=experiment.entries.filter(entry=>{
      if(filter==='unregistered'&&(!inventory||entry.version||entry.run?.result_kind!=='training'||!entry.checkpoint))return false
      if(filter&&filter!=='unregistered'&&entry.version?.status!==filter)return false
      const text=[groupName(experiment),experiment.key,entry.version?.name,entryModel(entry),entry.run?.task??entry.version?.task,entryRole(entry)]
      return text.join(' ').toLowerCase().includes(search.trim().toLowerCase())
    })
    return entries.length?[{experiment,entries}]:[]
  })
  const completedCount=experiments.length
  return <>
    <section className="panel min-w-0 p-4" aria-label="Trainer library">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <h2 className="text-xl font-semibold tracking-tight sm:text-2xl">Model library</h2>
          <p className="mt-1 max-w-5xl text-sm text-gray-400">One model card per completed training run. Choose the best or last checkpoint to inspect its metrics, evaluate it or use it for annotation. Unregistered checkpoints are ready for evaluation. Register a chosen checkpoint to manage it in Model Lake or use it for annotation; registration does not activate it.</p>
        </div>
        <TrainerRefreshButton disabled={busy||registryBusy} onRefresh={()=>{refreshRegistry();void load(null)}}/>
      </div>
      {inventory && <ExternalWeights key={scope} authority={authority} inventory={inventory}
        disabled={registryBusy || !registryFresh} refresh={refreshRegistry}/>}
      <dl className="mt-4 grid gap-2 sm:grid-cols-2">
        <div className="rounded-md border border-gray-700 bg-gray-900/50 p-3">
          <dt className="text-sm text-gray-400">Completed training runs{page?.next_after_run_id?' (loaded)':''}</dt>
          <dd className="mt-1 text-2xl font-semibold tabular-nums">{page?completedCount:'—'}</dd>
        </div>
        <div className="rounded-md border border-gray-700 bg-gray-900/50 p-3">
          <dt className="text-sm text-gray-400">Registered checkpoints</dt>
          <dd className="mt-1 text-2xl font-semibold tabular-nums">{inventory?.versions.length??'—'}</dd>
        </div>

      </dl>
      {!inventory&&<p className="mt-3 text-sm text-gray-400">Registration and annotation state are not available. Completed results remain readable.</p>}
      <div className="mt-4 flex flex-wrap items-end justify-between gap-3 border-t border-gray-700 pt-4">
        <div className="flex flex-wrap gap-1" role="group" aria-label="Filter models">
          {([['','All'],['unregistered','Not registered'],['candidate','Candidates'],['active','Active'],['superseded','Superseded'],['rejected','Rejected']] as const).map(([id,label])=>
            <button type="button" key={id} aria-pressed={filter===id} onClick={()=>setFilter(id)}
              className={`min-h-11 rounded-lg px-3 text-sm font-medium ${filter===id?'bg-blue-600 text-white':'text-gray-300 hover:bg-gray-700'}`}>{label}</button>)}
        </div>
        <label className="text-xs text-gray-400">Search loaded models<input className="input mt-1 block max-w-full" value={search} onChange={event=>setSearch(event.target.value)} placeholder="Experiment, model or run ID"/></label>
      </div>
      {error&&<p role="alert" className="mt-3 text-sm text-amber-300">Model results could not be verified: {error}{page?' · Showing previously loaded results.':''}</p>}
      {busy&&!page&&<p role="status" className="mt-3 text-xs text-gray-400">Reading completed training and test summaries…</p>}
      {page?.evaluation_pending&&<p role="status" className="mt-2 text-xs text-sky-300">Evaluation in progress{activity && "intake_id" in activity && activity.intake_id ? ` · Original weights ${short(activity.intake_id)} · ${activity.dataset==='independent_test'?'Held-out test set':'Training validation set'}` : activity?.source_run_id?` · ${knownRuns.get(activity.source_run_id)?.experiment_name??short(activity.source_run_id)} · ${activity.checkpoint_role==='best'?'Best':'Last'} checkpoint · ${activity.dataset==='independent_test'?'Held-out test set':'Training validation set'}`:''} · Results update after completion.</p>}
      {statusError&&<p role="alert" className="mt-2 text-xs text-amber-300">Evaluation status temporarily unavailable. Retrying status only.</p>}
      {busy&&page&&!page.evaluation_pending&&<p role="status" className="mt-3 text-xs text-gray-400">Updating recorded results…</p>}
      {!fresh&&page&&!busy&&<p className="mt-2 text-xs text-gray-400">Previously loaded results · not freshly verified.</p>}
      {!busy&&page&&!error&&!visible.length&&<div className="mt-3 rounded-md border border-dashed border-gray-700 p-5 text-sm text-gray-400">
        {experiments.length?'No matching loaded models.':page.next_after_run_id?'No completed models on this history page. Load more history.':'No completed training models yet. Start a new training or follow an existing experiment in Training runs.'}
      </div>}
      <ul className="mt-3 grid min-w-0 gap-3 xl:grid-cols-2">{visible.map(({experiment,entries})=><li key={experiment.key} className="min-w-0">
        <LibraryCard experiment={experiment} entries={entries} scope={scope} inventory={registryFresh?inventory:null} selected={selected} openVersion={openVersion}
          group={group} groupSample={groupSample} tests={tests} validations={page?.validation_results??[]} more={!!page?.next_after_run_id||!page||!!error} loading={busy&&!page}/>
      </li>)}</ul>
      {page?.next_after_run_id&&<div className="mt-4 flex flex-wrap items-center gap-3">
        <button type="button" className="btn-secondary min-h-11" disabled={busy} onClick={()=>void load(page.next_after_run_id)}>Load more history</button>
        <p className="text-xs text-gray-400">More recorded runs and evaluations are available. Counts and search cover loaded results.</p>
      </div>}
    </section>
    <TrainerTestComparison scope={scope} authority={authority} inventory={registryFresh?inventory:null} registryBusy={registryBusy} rows={tests} group={group} onGroupChange={setSelectedGroup} loaded={!!page} busy={busy}
      unavailable={excluded} more={!!page?.next_after_run_id} onRefresh={()=>void load(null)} onRegistered={refreshRegistry}
      names={new Map((page?.items??[]).map(run=>[run.run_id,run.experiment_name||displayModel(run)]))}/>
  </>
}
