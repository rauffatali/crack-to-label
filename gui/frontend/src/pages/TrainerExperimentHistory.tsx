import axios from 'axios'
import {Fragment,useEffect,useMemo,useRef,useState} from 'react'
import {Link,useNavigate} from 'react-router-dom'
import {api,unsupportedTrainerRead,type TrainerRun,type TrainerSubmission,type TrainerAuthority,type TrainerContext,type TrainerHistoryPage,type TrainerHistoryArchive,type TrainerArchiveEntry,type TrainerRunRecovery,type TrainerDeletionPreview,type TrainerArtifactCleanupPreview} from '../api/client'
import {useStore} from '../store'
import {bindTrainerCache,peekTrainerDisplay,saveTrainerDisplay,readTrainerDisplay,trainerGeneration,peekTrainerUi,saveTrainerUi,useTrainerReadCache} from '../api/trainerReadCache'
import {pendingTrainerOperations,type PendingTrainerOperation} from '../api/trainerPending'
import LocalTrainingPanel from '../components/trainer/LocalTrainingPanel'
import {TrainerRefreshButton} from '../components/trainer/TrainerPresentation'
import {IcoBack} from '../components/icons/Icons'
import {TrainerRetry,describe,failureMessage} from './TrainerSubmissionHistory'
import {buildExperiments,entryFor,archiveKey,sameEntry,cleanupChoice,sameChoice,mergeRun,evaluationSource,evaluationTitle,type Attempt,type CleanupChoice} from './trainerHistory'

const recoveryLabel:Record<TrainerRunRecovery['status'],string>={
  not_started:'Execution has not started.',
  terminal:'The run has a recorded terminal state.',
  busy:'Another operation holds the Trainer lock. Check again after it completes.',
  unverified:'Worker ownership could not be verified. Manual intervention is required.',
  alive_unowned:'The recorded worker is alive, but the current Trainer does not own it.',
  cessation_observed:'The recorded worker has stopped. Manual intervention is required.',
  requires_intervention:'Runtime or output evidence is incomplete. Manual intervention is required.',
}
function HistoryColumns({nested=false}:{nested?:boolean}){
  // Both tables use the full history width (including its scrollable minimum).
  // Only the name and action columns absorb the evaluation panel's insets:
  // 5rem left, 1rem right, 1px borders, and a 0.25rem narrower checkbox column.
  const width=(share:number,inset='')=>({width:`calc(${share} * max(var(--history-min-width),100cqw)${nested?inset:''})`})
  return <colgroup><col className={nested?'w-9':'w-10'}/>
    <col style={width(.28,' - 4.75rem - 1px')}/><col style={width(.16)}/><col/>
    <col style={width(.24,' - 1rem - 1px')}/>
  </colgroup>
}

const activeStates=['CREATED','STARTING','RUNNING','CANCEL_REQUESTED']
const short=(value:string)=>value.slice(0,12)

function RunRecovery({scope,run}:{scope:string;run:TrainerRun}){
  const [message,setMessage]=useState('')
  const [checking,setChecking]=useState(false)
  async function check(){
    setChecking(true);setMessage('')
    try{
      const observed=await api.checkTrainerRunRecovery(scope,run)
      const sameRun=observed.project_scope===scope&&observed.run_id===run.run_id
      if(sameRun&&observed.status==='cessation_observed'&&!observed.requires_intervention&&observed.revision===run.revision+1){
        setMessage('Worker group stopped and checkpoint recovery verified. Refresh the run to see its interrupted state.')
      }else{
        setMessage(sameRun&&observed.revision===run.revision?
          recoveryLabel[observed.status]:'Run status changed. Refresh the run before checking again.')
      }
    }catch(failure){
      setMessage(axios.isAxiosError(failure)&&failure.response?.status===409?
        'Recovery could not be verified. Check the latest run state and try again.':'Recovery status is currently unavailable.')
    }finally{setChecking(false)}
  }
  return <div>
    <button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={checking} onClick={()=>void check()}>
      {checking?'Checking recovery…':'Check recovery'}
    </button>
    {message&&<p role="status" className="mt-1 text-xs text-gray-300">{message}</p>}
  </div>
}
function kindLabel(attempt:Attempt){
  if(attempt.run?.continuation)return attempt.run.continuation.mode==='expanded'?'Expanded training':attempt.run.continuation.mode==='recovery'?'Recovered training':'Continued training'
  if(attempt.receipt?.kind==='retry'||attempt.run?.retry_of)return 'Training retry'
  if(attempt.receipt?.preparation_retry_of)return 'Preparation retry'
  return attempt.kind==='evaluation'?'Checkpoint evaluation':attempt.kind==='probe'?'Contract probe':'Training'
}
function category(attempt:Attempt){
  if(['Manual intervention required','Interrupted','Preparation ownership unverified','Preparation interrupted'].includes(attempt.label))return 'recovery'
  if(attempt.label==='Succeeded')return 'completed'
  if(['Failed','Cancelled'].includes(attempt.label))return 'unsuccessful'
  if(attempt.run||['Running','Cancellation requested'].includes(attempt.label))return 'execution'
  return 'setup'
}
type Draft={raw:string;name:string}
function browserDraft(scope:string):Draft|null{
  try{
    const raw=localStorage.getItem('ctl:trainer:guided:'+scope)
    if(!raw||raw.length>1048576||pendingTrainerOperations(scope).some(op=>op.kind==='training'))return null
    const draft=JSON.parse(raw)
    if(!draft||typeof draft!=='object'||draft.savedId||typeof draft.name!=='string'||!draft.name.trim())return null
    return {raw,name:draft.name.slice(0,80)}
  }catch{return null}
}
type HistoryUi={runPages:number;receiptPages:number;mode:'current'|'archived';filter:string;search:string;expanded:string[]}
type HistoryDisplay={runs:TrainerRun[];receipts:TrainerSubmission[];archive:TrainerHistoryArchive;moreRuns:boolean;moreReceipts:boolean}
type Review={operation:'archive'|'restore';choices:CleanupChoice[];revision:number}
type DeletionReview={preview:TrainerDeletionPreview;names:string[]}
type ArtifactReview={preview:TrainerArtifactCleanupPreview;names:string[]}
const deletionBlockers:Record<string,string>={
  registered_intake_evidence:'Imported checkpoint evaluation evidence - protected by Model Lake',
  registered_checkpoint:'Registered checkpoint — protected by Model Lake',
  registered_evaluation_evidence:'Registered evaluation evidence — protected by Model Lake',
  dependent_evaluation:'Dependent evaluation — select it in the same deletion batch',
  dependent_evaluation_receipt:'Dependent evaluation receipt — select it in the same deletion batch',
  dependent_training:'Dependent training run — checkpoint lineage is protected',
  pending_linked_retry:'Pending linked retry — finish or cancel it first',
  execution_not_terminal:'Execution still active or ownership unresolved',
}
function logicalSize(bytes:number){
  return bytes<1024?`${bytes} B`:bytes<1024**2?`${(bytes/1024).toFixed(1)} KiB`:
    bytes<1024**3?`${(bytes/1024**2).toFixed(1)} MiB`:`${(bytes/1024**3).toFixed(2)} GiB`
}
function clearWizardPointer(scope:string,entries:TrainerArchiveEntry[]){
  try{
    const key='ctl:trainer:guided:'+scope
    const saved=JSON.parse(localStorage.getItem(key)??'{}')
    if(entries.some(entry=>entry.kind==='submission'&&entry.id===saved.savedId)&&
        !pendingTrainerOperations(scope).some(op=>op.intent.submission_id===saved.savedId)){
      localStorage.setItem(key,JSON.stringify({...saved,savedId:'',editingFrom:'',name:'',description:''}))
    }
  }catch{/* Durable history remains authoritative. */}
}

export default function TrainerExperimentHistory({submittedRun,follow}:{submittedRun:string|null;follow:(id:string)=>void}){
  const path=useStore(store=>store.datasetPath)
  const addToast=useStore(store=>store.addToast)
  const initialUi=useRef(peekTrainerUi<HistoryUi>(path,'history-ui')).current
  const displayKey='history-view:'+(submittedRun??'')
  const [scope,setScope]=useState<string|null>(null)
  const credentials=useRef<TrainerAuthority|null>(null)
  const [combined,setCombined]=useState<TrainerContext|null>(null)
  const [historyFresh,setHistoryFresh]=useState(false)
  const [freshGeneration,setFreshGeneration]=useState(-1)
  const cacheGeneration=useTrainerReadCache(store=>store.generation)
  const [scopeError,setScopeError]=useState('')
  const [runs,setRuns]=useState<TrainerRun[]|null>(null)
  const [receipts,setReceipts]=useState<TrainerSubmission[]|null>(null)
  const [archive,setArchive]=useState<TrainerHistoryArchive|null>(null)
  const [runError,setRunError]=useState('')
  const [receiptError,setReceiptError]=useState('')
  const [archiveError,setArchiveError]=useState('')
  const [runPages,setRunPages]=useState(initialUi?.runPages??1)
  const [receiptPages,setReceiptPages]=useState(initialUi?.receiptPages??1)
  const [moreRuns,setMoreRuns]=useState(false)
  const [moreReceipts,setMoreReceipts]=useState(false)
  const [refresh,setRefresh]=useState(0)
  const [pollTick,setPollTick]=useState(0)
  const [visible,setVisible]=useState(()=>document.visibilityState!=='hidden')
  const [pending,setPending]=useState<string|null>(null)
  const [message,setMessage]=useState('')
  const [unconfirmed,setUnconfirmed]=useState<PendingTrainerOperation[]>([])
  const [draft,setDraft]=useState<Draft|null>(null)
  const [mode,setMode]=useState<'current'|'archived'>(initialUi?.mode??'current')
  const [filter,setFilter]=useState(initialUi?.filter??'')
  const [search,setSearch]=useState(initialUi?.search??'')
  const [expanded,setExpanded]=useState<Set<string>>(()=>new Set((initialUi?.expanded??[]).filter(key=>key.startsWith('run:')||key.startsWith('submission:'))))
  const [selected,setSelected]=useState<CleanupChoice[]>([])
  const [review,setReview]=useState<Review|null>(null)
  const [deletionReview,setDeletionReview]=useState<DeletionReview|null>(null)
  const [artifactReview,setArtifactReview]=useState<ArtifactReview|null>(null)
  const [cleaning,setCleaning]=useState(false)
  const [runLoading,setRunLoading]=useState(false)
  const [receiptLoading,setReceiptLoading]=useState(false)
  const navigate=useNavigate()
  const reload=()=>setRefresh(value=>value+1)

  useEffect(()=>{
    const controller=new AbortController()
    async function readScope(){
      try{
        let id:string
        let context:TrainerContext|null=null
        try{context=await api.getTrainerContext(controller.signal,false);id=context.project_scope}
        catch(issue){
          if(!unsupportedTrainerRead(issue))throw issue
          try{id=await api.getTrainerProject(controller.signal)}
          catch(failure){
            if(!axios.isAxiosError(failure)||failure.response?.status!==404)throw failure
            const cap=await api.getTrainerCapabilities()
            if(controller.signal.aborted)return
            credentials.current=cap;id=cap.project_scope
          }
        }
        if(!controller.signal.aborted){
          if(scope&&scope!==id){
            credentials.current=null;setRuns(null);setReceipts(null);setArchive(null)
            setSelected([]);setReview(null);setDeletionReview(null);setArtifactReview(null);setDraft(null);setUnconfirmed([])
            setExpanded(new Set());setMode('current');setRunPages(1);setReceiptPages(1)
          }
          if(context?.history_version===1){
            const previous=useTrainerReadCache.getState().binding
            const changed=!!previous&&(previous.path!==path||previous.scope!==id||previous.token!==context.control_token)
            bindTrainerCache(path,id,context.control_token)
            if(changed){
              setRuns(null);setReceipts(null);setArchive(null);setHistoryFresh(false)
              setRunPages(1);setReceiptPages(1);setSearch('');setFilter('');setMode('current');setExpanded(new Set());setSelected([])
            }
            if(!scope||scope!==id||changed){
              const cached=peekTrainerDisplay<HistoryDisplay>(id,displayKey)
              if(cached){
                setRuns(cached.runs);setReceipts(cached.receipts);setArchive(cached.archive)
                setMoreRuns(cached.moreRuns);setMoreReceipts(cached.moreReceipts)
              }
              setHistoryFresh(false)
            }
            credentials.current=context
            setCombined(context)
          }else setCombined(null)
          setScope(id);setScopeError('')
        }
      }catch{if(!controller.signal.aborted){setHistoryFresh(false);setScopeError('Project training history is currently unavailable.')}}
    }
    void readScope()
    return()=>controller.abort()
  },[refresh,path])
  useEffect(()=>{
    if(!scope||combined)return
    const controller=new AbortController()
    async function read(){
      setRunLoading(true)
      try{
        let cursor:string|null=null
        const items:TrainerRun[]=[]
        for(let i=0;i<runPages;i++){
          const page=await api.getTrainerRuns(scope!,cursor,controller.signal,true)
          items.push(...page.items);cursor=page.next_after_run_id
          if(!cursor)break
        }
        if(submittedRun&&!items.some(run=>run.run_id===submittedRun)){
          try{
            const run=await api.getTrainerRun(scope!,submittedRun,controller.signal)
            if(run.run_id===submittedRun)items.unshift(run)
          }catch(issue){if(!axios.isAxiosError(issue)||issue.response?.status!==404)throw issue}
        }
        if(controller.signal.aborted)return
        setRuns(old=>[...new Map(items.map(run=>[run.run_id,mergeRun(old?.find(item=>item.run_id===run.run_id),run)])).values()])
        setMoreRuns(!!cursor);setRunError('')
      }catch(issue){
        if(controller.signal.aborted)return
        if(axios.isAxiosError(issue)&&issue.response?.status===404){setRuns([]);setMoreRuns(false);setRunError('')}
        else setRunError('Training history is currently unavailable.')
      }finally{if(!controller.signal.aborted)setRunLoading(false)}
    }
    void read()
    return()=>controller.abort()
  },[scope,submittedRun,runPages,refresh,pollTick,combined])
  useEffect(()=>{
    if(!scope||combined)return
    const controller=new AbortController()
    async function read(){
      setReceiptLoading(true);setUnconfirmed(pendingTrainerOperations(scope!));setDraft(browserDraft(scope!))
      try{
        const cap=credentials.current??await api.getTrainerCapabilities()
        if(controller.signal.aborted)return
        if(cap.project_scope!==scope)throw new Error('Project changed.')
        credentials.current=cap
        let cursor:string|null=null
        const items:TrainerSubmission[]=[]
        for(let i=0;i<receiptPages;i++){
          const page=await api.getTrainerSubmissions(cap,controller.signal,cursor,true)
          if(page.project_scope!==scope)throw new Error('Project changed.')
          items.push(...page.items.filter(item=>item.scope_id===scope));cursor=page.next_after_submission_id
          if(!cursor)break
        }
        if(controller.signal.aborted)return
        setReceipts([...new Map(items.map(row=>[row.submission_id,row])).values()])
        setMoreReceipts(!!cursor);setReceiptError('')
      }catch(issue){
        if(controller.signal.aborted)return
        if(axios.isAxiosError(issue)&&issue.response?.status===403)credentials.current=null
        setReceiptError('Submission history is currently unavailable.')
      }
      try{
        if(credentials.current?.project_scope===scope){
          const value=await api.getTrainerHistoryArchive(credentials.current,controller.signal)
          if(!controller.signal.aborted){setArchive(old=>old&&old.revision>value.revision?old:value);setArchiveError('')}
        }else if(!controller.signal.aborted){
          setArchiveError('Archive is unavailable. Showing retained history without hiding records.')
        }
      }catch(issue){
        if(!controller.signal.aborted){
          if(axios.isAxiosError(issue)&&issue.response?.status===403)credentials.current=null
          setArchiveError('Archive is unavailable. Showing retained history without hiding records.')
        }
      }finally{if(!controller.signal.aborted)setReceiptLoading(false)}
    }
    void read()
    return()=>controller.abort()
  },[scope,receiptPages,refresh,pollTick,combined])
  useEffect(()=>{
    if(!combined||!scope||combined.project_scope!==scope||cleaning||pending)return
    const controller=new AbortController()
    async function read(){
      setRunLoading(true);setReceiptLoading(true);setUnconfirmed(pendingTrainerOperations(scope!));setDraft(browserDraft(scope!))
      const generation=trainerGeneration()
      try{
        let runCursor:string|null=null,receiptCursor:string|null=null
        let runRemaining=runPages*25,receiptRemaining=receiptPages*12
        const runItems:TrainerRun[]=[],receiptItems:TrainerSubmission[]=[]
        let state:TrainerHistoryArchive|null=null
        let first=true
        while(runRemaining>0||receiptRemaining>0){
          const runLimit=Math.min(100,Math.max(1,runRemaining))
          const receiptLimit=Math.min(100,Math.max(1,receiptRemaining))
          const params={after_run_id:runCursor,after_submission_id:receiptCursor,run_limit:runLimit,
            submission_limit:receiptLimit,include_run_id:first?submittedRun:null}
          const key='history-page:'+JSON.stringify(params)
          const page:TrainerHistoryPage=await readTrainerDisplay(scope!,key,controller.signal,
            signal=>api.getTrainerHistory(combined!,params,signal))
          if(controller.signal.aborted||generation!==trainerGeneration())return
          if(state&&page.archive.revision!==state.revision)throw new Error('History changed during pagination.')
          state=page.archive
          if(runRemaining>0){runItems.push(...page.runs);runCursor=page.next_after_run_id;runRemaining=runCursor?Math.max(0,runRemaining-runLimit):0}
          if(receiptRemaining>0){receiptItems.push(...page.submissions);receiptCursor=page.next_after_submission_id;receiptRemaining=receiptCursor?Math.max(0,receiptRemaining-receiptLimit):0}
          first=false
        }
        if(!state||controller.signal.aborted||generation!==trainerGeneration())return
        const next:HistoryDisplay={runs:[...new Map(runItems.map(run=>[run.run_id,run])).values()],
          receipts:[...new Map(receiptItems.map(receipt=>[receipt.submission_id,receipt])).values()],
          archive:state,moreRuns:!!runCursor,moreReceipts:!!receiptCursor}
        setRuns(old=>next.runs.map(run=>mergeRun(old?.find(item=>item.run_id===run.run_id),run)))
        setReceipts(next.receipts);setArchive(old=>old&&old.revision>state!.revision?old:state)
        setMoreRuns(next.moreRuns);setMoreReceipts(next.moreReceipts)
        setRunError('');setReceiptError('');setArchiveError('');setFreshGeneration(generation);setHistoryFresh(true)
        saveTrainerDisplay(scope!,displayKey,next,generation)
      }catch(issue){
        if(!controller.signal.aborted){
          setHistoryFresh(false);setRunError('Training history is currently unavailable.')
          if(axios.isAxiosError(issue)&&issue.response?.status===403){credentials.current=null;reload()}
        }
      }finally{if(!controller.signal.aborted){setRunLoading(false);setReceiptLoading(false)}}
    }
    void read()
    return()=>controller.abort()
  },[combined,scope,submittedRun,runPages,receiptPages,pollTick,cacheGeneration,cleaning,pending])
  useEffect(()=>{
    // Previous-attempt disclosure can survive navigation; evaluation groups
    // always start closed on entry and open only by explicit user action.
    if(scope&&combined)saveTrainerUi(scope,'history-ui',{runPages,receiptPages,mode,filter,search,
      expanded:[...expanded].filter(key=>key.startsWith('run:')||key.startsWith('submission:'))})
  },[scope,combined,runPages,receiptPages,mode,filter,search,expanded])

  const busy=cleaning||pending!==null
  const historyStale=!!combined&&(!historyFresh||freshGeneration!==cacheGeneration)
  const reviewing=!!review||!!deletionReview||!!artifactReview
  const readFailure=!!scopeError||!!runError||!!receiptError||!!archiveError
  const unresolved=readFailure||unconfirmed.length>0
  const activeWork=useMemo(()=>{
    const current=new Map((runs??[]).map(run=>[run.run_id,run]))
    for(const receipt of receipts??[]){
      const run=receipt.associated_run
      if(run&&run.run_id===receipt.run_id&&run.submission_id===receipt.submission_id)
        current.set(run.run_id,mergeRun(current.get(run.run_id),run))
    }
    return [...current.values()].some(run=>activeStates.includes(run.state))||
      (receipts??[]).some(receipt=>(!receipt.run_id||!current.has(receipt.run_id))&&
        ['preparing','running','cancel_requested'].includes(receipt.status))
  },[runs,receipts])
  // Only watch changing operations (or recover transient read failures).
  // Background reads never drive the manual refresh button's disabled state.
  useEffect(()=>{
    if(!visible||busy||reviewing||runLoading||receiptLoading||!scope&& !scopeError||
       (!activeWork&&!unresolved))return
    const timer=setTimeout(()=>scopeError?reload():setPollTick(value=>value+1),activeWork?3000:readFailure?5000:10000)
    return()=>clearTimeout(timer)
  },[visible,busy,reviewing,runLoading,receiptLoading,scope,scopeError,activeWork,readFailure,unresolved,pollTick,refresh])
  useEffect(()=>{
    let last=0
    const focused=()=>{
      if(document.visibilityState==='hidden'||busy||reviewing)return
      const now=Date.now()
      if(now-last<250)return
      last=now;reload()
    }
    const visibility=()=>{
      setVisible(document.visibilityState!=='hidden')
      if(document.visibilityState!=='hidden')focused()
    }
    window.addEventListener('focus',focused);document.addEventListener('visibilitychange',visibility)
    return()=>{window.removeEventListener('focus',focused);document.removeEventListener('visibilitychange',visibility)}
  },[busy,reviewing])
  async function freshCredentials(){
    const cap=await api.getTrainerContext()
    if(cap.project_scope!==scope)throw new Error('Project changed.')
    if(cap.history_version===1)bindTrainerCache(path,cap.project_scope,cap.control_token)
    credentials.current=cap
    return cap
  }
  async function receiptAction(receipt:TrainerSubmission,action:'recover'|'resume'|'launch'|'cancel'){
    if(pending||cleaning||historyStale)return
    setPending(receipt.submission_id);setMessage('')
    try{
      const cap=await freshCredentials()
      const result=action==='recover'?await api.acknowledgeTrainerSubmission(cap,receipt):
        action==='cancel'?await api.getTrainerSubmission(cap,receipt.submission_id,true):
          await api.continueTrainerPreparation(cap,receipt,action==='launch')
      if(result.scope_id!==scope||result.submission_id!==receipt.submission_id)throw new Error('Receipt identity changed.')
      setReceipts(old=>old?.map(item=>item.submission_id===result.submission_id?{...item,...result}:item)??[result])
      if(result.run_id&&action==='launch')follow(result.run_id)
    }catch(issue){setMessage(failureMessage(issue)||'The preparation action could not be confirmed. Refresh its status.')}
    finally{setPending(null);reload()}
  }
  async function resolve(operation:PendingTrainerOperation,submit:boolean){
    if(pending||cleaning||historyStale)return
    setPending(operation.intent.submission_id);setMessage('')
    try{
      const receipt=await api.recoverTrainerOperation(await freshCredentials(),operation,submit)
      if(receipt.run_id)follow(receipt.run_id)
    }catch{setMessage('The request remains unconfirmed. Its saved operation ID can be used again.')}
    finally{setPending(null);if(scope)setUnconfirmed(pendingTrainerOperations(scope));reload()}
  }
  async function cancel(run:TrainerRun){
    if(!scope||pending||cleaning||historyStale)return
    setPending(run.run_id);setMessage('')
    try{
      const updated=await api.cancelTrainerRun(scope,run)
      if(updated.run_id!==run.run_id)throw new Error('Run changed.')
      setRuns(old=>[...new Map([...(old??[]).map(item=>[item.run_id,item] as const),
        [updated.run_id,mergeRun(old?.find(item=>item.run_id===updated.run_id),updated)] as const]).values()])
    }catch{setMessage('Cancellation could not be confirmed. Check the current run state before retrying.')}
    finally{setPending(null);reload()}
  }
  function showResult(run:TrainerRun){navigate(`/trainer?view=results&run=${run.run_id}`)}
  function deleteDraft(){
    if(!scope||!draft||cleaning||pending)return
    if(!window.confirm(`Delete the unsent draft “${draft.name}”? No submitted experiment or data will be changed.`))return
    try{
      const current=browserDraft(scope)
      if(!current||current.raw!==draft.raw)throw new Error('Draft changed.')
      localStorage.removeItem('ctl:trainer:guided:'+scope);setDraft(null)
      addToast('Unsent draft deleted.','success',5000)
    }catch{setMessage('The draft changed or could not be removed. Refresh before trying again.');setDraft(browserDraft(scope))}
  }

  const pendingDeletion=archive?.pending_deletion??[]
  const removedEntries=[...(archive?.deleted??[]),...pendingDeletion]
  const removedRuns=new Set(removedEntries.flatMap(entry=>entry.kind==='run'?[entry.id]:entry.run_id?[entry.run_id]:[]))
  const removedReceipts=new Set(removedEntries.filter(entry=>entry.kind==='submission').map(entry=>entry.id))
  const groups=useMemo(()=>buildExperiments((receipts??[]).filter(receipt=>!removedReceipts.has(receipt.submission_id)&&
    (!receipt.run_id||!removedRuns.has(receipt.run_id))),
    (runs??[]).filter(run=>!removedRuns.has(run.run_id)&&(!run.submission_id||!removedReceipts.has(run.submission_id)))),[receipts,runs,archive])
  const all=groups.flatMap(group=>[...group.attempts,...group.evaluations])
  const archiveEntries=archiveError?[]:(archive?.entries??[]).filter(entry=>!removedEntries.some(item=>archiveKey(item)===archiveKey(entry)))
  const byArchive=new Map(archiveEntries.map(entry=>[archiveKey(entry),entry]))
  function matchingArchive(attempt:Attempt):TrainerArchiveEntry|undefined {
    const entry=entryFor(attempt)
    if(entry){
      const saved=byArchive.get(archiveKey(entry))
      return saved&&sameEntry(entry,saved)?saved:undefined
    }
    // Association receipts are immutable at revision 3. A run read verifies
    // the reciprocal association, even if the receipt is on an older page.
    const run=attempt.run
    if(!attempt.receipt&&run?.submission_id){
      const saved=byArchive.get('submission:'+run.submission_id)
      if(saved?.revision===3&&saved.run_id===run.run_id&&saved.run_revision===run.revision)return saved
    }
  }
  const archived=(attempt:Attempt)=>!!matchingArchive(attempt)
  const eligible=(attempt:Attempt)=>(mode==='archived'?archived(attempt):!archived(attempt))&&(!filter||category(attempt)===filter)
  const visibleGroups=groups.flatMap(group=>{
    const term=search.trim().toLowerCase()
    const matches=[...group.attempts,...group.evaluations].some(attempt=>
      [group.name,attempt.name,attempt.model,attempt.receipt?.submission_id,attempt.run?.run_id,
        evaluationSource(attempt),attempt.kind==='evaluation'?evaluationTitle(attempt):''].join(' ').toLowerCase().includes(term))
    const evaluations=group.evaluations.filter(eligible)
    const attempts=group.attempts.filter(attempt=>eligible(attempt)||evaluations.some(child=>evaluationSource(child)===attempt.run?.run_id))
    return matches&&attempts.length?[{...group,attempts,evaluations}]:[]
  })
  const displayGroups=visibleGroups.flatMap(group=>{
    const children=(attempt:Attempt)=>group.evaluations.filter(child=>evaluationSource(child)===attempt.run?.run_id)
    // An older attempt with a visible evaluation remains its exact parent,
    // even when unrelated previous attempts are collapsed.
    const optional=group.attempts.slice(1).filter(attempt=>!children(attempt).length)
    const hiddenArchived=groups.find(item=>item.key===group.key)?.attempts.filter(archived).length??0
    return group.attempts.flatMap((attempt,index)=>{
      const linked=children(attempt)
      if(index>0&&!expanded.has(group.key)&&!linked.length)return []
      const disclosureKey='show-evaluations:'+attempt.run?.run_id
      const open=!!linked.length&&expanded.has(disclosureKey)
      const parent={attempt,name:group.name,group:group.key,previous:index>0,others:index===0?optional.length:0,
        hiddenArchived,nested:false,contextOnly:!eligible(attempt),linked:linked.length,open,disclosureKey}
      return [{parent,children:open?linked.map(child=>({attempt:child,name:evaluationTitle(child),group:group.key,
        previous:false,others:0,hiddenArchived:0,nested:true,contextOnly:false,linked:0,open:false,disclosureKey:''})):[]}]
    })
  })
  const displayRows=displayGroups.flatMap(({parent,children})=>[parent,...children])
  const unmatched=mode==='archived'?archiveEntries.filter(entry=>!all.some(attempt=>{
    const current=matchingArchive(attempt)
    return current&&sameEntry(current,entry)
  })).filter(entry=>!search||entry.id.includes(search.trim().toLowerCase())):[]
  const choices:CleanupChoice[]=[]
  function choiceFor(attempt:Attempt,name:string):CleanupChoice|null{
    if(historyStale||!archive||archiveError||pendingDeletion.length||receiptError&&attempt.receipt||runError&&attempt.run&&!attempt.receipt)return null
    if(mode==='archived'){
      const entry=matchingArchive(attempt)
      return entry?{key:attempt.key,name,entry}:null
    }
    const entry=entryFor(attempt)
    if(!entry)return null
    if(byArchive.has(archiveKey(entry))||unconfirmed.some(op=>op.intent.submission_id===attempt.receipt?.submission_id))return null
    return cleanupChoice(attempt,name)
  }
  for(const item of displayRows){
    const choice=item.contextOnly?null:choiceFor(item.attempt,item.name)
    if(choice)choices.push(choice)
  }
  if(!historyStale&&!pendingDeletion.length)for(const entry of unmatched)choices.push({key:'archived:'+archiveKey(entry),name:'Retained '+entry.kind+' '+short(entry.id),entry})
  const validSelected=selected.filter(choice=>choices.some(current=>current.key===choice.key&&sameChoice(current,choice)))
  const selectedStale=validSelected.length!==selected.length
  const canClearArtifacts=(choice:CleanupChoice)=>combined?.artifact_cleanup_version===1&&
    displayRows.some(row=>row.attempt.key===choice.key&&row.attempt.run?.state==='SUCCEEDED'&&
      row.attempt.run.result?.kind==='ultralytics_train_v1')
  const monitored=submittedRun?all.find(attempt=>attempt.run?.run_id===submittedRun&&attempt.kind==='training'&&!archived(attempt))?.run:undefined
  const currentAttempts=groups.flatMap(group=>group.attempts.find(attempt=>attempt.kind!=='evaluation'&&!archived(attempt))??[])
  const currentEvaluations=all.filter(attempt=>attempt.kind==='evaluation'&&!archived(attempt))
  const currentJobs=[...currentAttempts,...currentEvaluations]
  const counts={
    current:currentAttempts.length,
    completed:currentAttempts.filter(attempt=>category(attempt)==='completed').length,
    evaluations:currentEvaluations.length,
    active:currentJobs.filter(attempt=>['execution','setup'].includes(category(attempt))).length,
    attention:currentJobs.filter(attempt=>['unsuccessful','recovery'].includes(category(attempt))).length,
  }
  const toggle=(choice:CleanupChoice,checked:boolean)=>setSelected(old=>checked?
    old.length<50?[...old.filter(item=>item.key!==choice.key),choice]:old:old.filter(item=>item.key!==choice.key))
  function begin(items:CleanupChoice[]){
    if(!archive||!items.length||cleaning||pending||pendingDeletion.length)return
    setReview({operation:mode==='archived'?'restore':'archive',choices:items,revision:archive.revision});setMessage('')
  }
  async function confirm(){
    if(!review||cleaning||pending||!scope)return
    setCleaning(true);setMessage('')
    let cancelled=0,discardFailures=0
    const entries:TrainerArchiveEntry[]=[]
    const same=(state:TrainerHistoryArchive,entry:TrainerArchiveEntry)=>state.entries.some(row=>sameEntry(row,entry))
    try{
      const cap=await freshCredentials()
      const before=await api.getTrainerHistoryArchive(cap)
      if(before.revision!==review.revision)throw new Error('Archive changed. Refresh the reviewed selection.')
      for(const choice of review.choices){
        if(!choice.setup){entries.push(choice.entry);continue}
        try{
          const result=await api.discardTrainerPreparation(cap,choice.setup)
          cancelled++;entries.push({...choice.entry,revision:result.revision})
        }catch{discardFailures++}
      }
      if(entries.length){
        let after:TrainerHistoryArchive
        try{after=await api.updateTrainerHistoryArchive(cap,review.revision,review.operation,entries)}
        catch{after=await api.getTrainerHistoryArchive(cap)}
        if(!entries.every(entry=>review.operation==='archive'?same(after,entry):!same(after,entry)))
          throw new Error('Archive change could not be confirmed. Refresh history before retrying.')
        setArchive(after);setArchiveError('')
        if(review.operation==='archive')clearWizardPointer(scope,entries)
        const summary=`${entries.length} attempt${entries.length===1?'':'s'} ${review.operation==='archive'?'archived':'restored'}.`+
          (cancelled?` ${cancelled} unstarted setup${cancelled===1?'':'s'} cancelled.`:'')
        if(discardFailures)setMessage(summary+` ${discardFailures} setup removal${discardFailures===1?'':'s'} could not be confirmed; retained in history.`)
        else if(credentials.current?.project_scope===cap.project_scope)addToast(summary,'success',5000)
      }else setMessage('No setup removal could be confirmed. Refresh history before retrying.')
    }catch(issue){
      setMessage((issue instanceof Error?issue.message:'History change could not be confirmed.')+
        (cancelled?` ${cancelled} setup${cancelled===1?' was':'s were'} cancelled; archival was not confirmed.`:''))
    }finally{setCleaning(false);setReview(null);setSelected([]);reload()}
  }
  async function beginDeletion(entries:TrainerArchiveEntry[],names:string[]){
    if(historyStale||!archive||archiveError||busy||!entries.length)return
    setCleaning(true);setMessage('');setDeletionReview(null)
    try{
      const cap=await freshCredentials()
      const preview=await api.previewTrainerHistoryDeletion(cap,archive.revision,entries)
      setDeletionReview({preview,names})
    }catch(issue){
      setMessage(failureMessage(issue)||'Deletion preview could not be verified. Refresh history and try again.')
    }finally{setCleaning(false)}
  }
  async function confirmDeletion(){
    if(!deletionReview?.preview.preview_token||busy||!scope)return
    setCleaning(true);setMessage('')
    const preview=deletionReview.preview
    try{
      const cap=await freshCredentials()
      const result=await api.confirmTrainerHistoryDeletion(cap,preview)
      setArchive(result.archive);setArchiveError('')
      clearWizardPointer(scope,preview.entries)
      if(credentials.current?.project_scope===cap.project_scope)
        addToast(`${preview.entries.length} attempt${preview.entries.length===1?'':'s'} permanently deleted. ${logicalSize(result.reclaimed_bytes)} of verified generated files removed.`,'success',5000)
    }catch(issue){
      setMessage((failureMessage(issue)||'Deletion completion could not be confirmed.')+
        ' Refresh history. An interrupted deletion can be resumed from its retained authorization.')
    }finally{setDeletionReview(null);setSelected([]);setCleaning(false);reload()}
  }
  async function beginArtifactCleanup(items:CleanupChoice[]){
    if(historyStale||!archive||archiveError||busy||reviewing||!items.length||
      !items.every(canClearArtifacts)||pendingDeletion.length)return
    setCleaning(true);setMessage('')
    try{
      const cap=await freshCredentials()
      const preview=await api.previewTrainerArtifactCleanup(cap,archive.revision,items.map(item=>item.entry))
      if(credentials.current?.project_scope===cap.project_scope)
        setArtifactReview({preview,names:items.map(item=>item.name)})
    }catch(issue){
      setMessage(failureMessage(issue)||'Artifact cleanup preview could not be verified. Refresh history and try again.')
    }finally{setCleaning(false)}
  }
  async function confirmArtifactCleanup(){
    if(!artifactReview?.preview.preview_token||busy||!scope)return
    setCleaning(true);setMessage('')
    try{
      const cap=await freshCredentials()
      const result=await api.confirmTrainerArtifactCleanup(cap,artifactReview.preview)
      if(credentials.current?.project_scope===cap.project_scope)
        addToast(`Artifacts cleared from ${result.run_ids.length} run(s). ${logicalSize(result.reclaimed_bytes)} of redundant files removed. Weights and results retained.`,'success',5000)
    }catch(issue){
      setMessage((failureMessage(issue)||'Artifact cleanup completion could not be confirmed.')+
        ' Review a fresh preview to resume safely.')
    }finally{setArtifactReview(null);setSelected([]);setCleaning(false);reload()}
  }
  const changeMode=(value:'current'|'archived')=>{setMode(value);setSelected([]);setReview(null);setDeletionReview(null);setArtifactReview(null);setFilter('');setExpanded(new Set())}
  function row({attempt,name,group,previous,others,hiddenArchived,nested,contextOnly,linked,open,disclosureKey}:typeof displayRows[number]){
    const {receipt,run}=attempt
    const choice=contextOnly?null:choiceFor(attempt,name)
    const isSelected=!!choice&&selected.some(item=>item.key===choice.key&&sameChoice(item,choice))
    const statusClass=category(attempt)==='completed'?'border-emerald-500/30 bg-emerald-950/40 text-emerald-300':
      category(attempt)==='unsuccessful'?'border-rose-500/30 bg-rose-950/40 text-rose-300':
      category(attempt)==='execution'?'border-sky-500/30 bg-sky-950/40 text-sky-300':
      category(attempt)==='recovery'?'border-amber-500/30 bg-amber-950/40 text-amber-200':
      'border-gray-600 bg-gray-800 text-gray-200'
    const title=previous?name+' · previous attempt':name
    return <tr key={attempt.key} aria-label={title} className={`align-top ${nested?'border-t border-gray-800/80 first:border-t-0':`border-t border-gray-800 ${previous?'bg-gray-950/40':''}`}`}>
      <td className="p-2.5 pt-4"><input type="checkbox" className="accent-sky-500" aria-label={`Select ${title}`}
        checked={isSelected} disabled={!choice||busy||reviewing||(!isSelected&&selected.length>=50)}
        onChange={event=>choice&&toggle(choice,event.target.checked)}/></td>
      <th scope="row" className="p-2.5 font-normal text-left min-w-48">
        {previous&&<p className="mb-1 text-[10px] uppercase tracking-wide text-gray-500">Previous attempt</p>}
        {contextOnly&&<p className="mb-1 text-xs text-gray-400">Source training · outside current filter</p>}
        {receipt?.prepare_only&&mode==='current'?
          <Link className="font-semibold text-sky-300 hover:underline break-words" to={`/trainer?view=new&submission=${receipt.submission_id}`}>{name}</Link>:
          <p className="font-semibold text-gray-100 break-words">{name}</p>}
        <p className="mt-1 text-xs text-gray-400">{kindLabel(attempt)}{attempt.model?` · ${attempt.model}`:''}</p>
        <p className="mt-1 text-xs text-gray-500">{new Date(attempt.created).toLocaleString()}</p>
        {!previous&&others>0&&<button type="button" className="mt-2 text-xs text-sky-300 hover:underline"
          aria-expanded={expanded.has(group)} onClick={()=>setExpanded(old=>{const next=new Set(old);next.has(group)?next.delete(group):next.add(group);return next})}>
          {expanded.has(group)?'Hide':'Show'} {others} previous attempt{others===1?'':'s'}
        </button>}
        {attempt.kind==='evaluation'&&!nested&&<p className="mt-1 text-xs text-amber-200">Source training not loaded in this history page.</p>}
        {!previous&&hiddenArchived>0&&<p className="mt-1 text-xs text-gray-500">{hiddenArchived} archived attempt{hiddenArchived===1?'':'s'}</p>}
        <details className="group/identifiers mt-2 text-xs text-gray-500">
          <summary className="flex cursor-pointer list-none items-center gap-1 [&::-webkit-details-marker]:hidden">
            <span aria-hidden="true" className="rotate-180 group-open/identifiers:-rotate-90"><IcoBack/></span>
            Identifiers
          </summary>
          {run&&<p className="mt-1 break-all">Run <code>{run.run_id}</code></p>}
          {receipt&&<p className="mt-1 break-all">Receipt <code>{receipt.submission_id}</code></p>}
          {receipt?.experiment_description&&<p className="mt-1 whitespace-pre-wrap break-words">{receipt.experiment_description}</p>}
          {evaluationSource(attempt)&&<Link className="block mt-1 text-sky-300 hover:underline"
            to={`/trainer?view=results&run=${evaluationSource(attempt)}`}>Source training run</Link>}
        </details>
        {linked>0&&<button type="button" className="mt-1 flex min-h-8 items-center gap-1 rounded text-xs font-medium text-sky-300 hover:bg-gray-800/70 focus-visible:ring-2 focus-visible:ring-sky-400 disabled:opacity-50"
          disabled={busy||reviewing} aria-expanded={open} aria-controls={open?`history-evaluations-${run?.run_id}`:undefined}
          onClick={()=>{
            setExpanded(old=>{const next=new Set(old);open?next.delete(disclosureKey):next.add(disclosureKey);return next})
            if(open){
              // A collapsed group must not leave invisible cleanup selections.
              const keys=new Set(displayGroups.find(item=>item.parent.attempt.key===attempt.key)?.children.map(item=>item.attempt.key))
              setSelected(old=>old.filter(item=>!keys.has(item.key)))
            }
          }}>
          <span aria-hidden="true" className={open?'-rotate-90':'rotate-180'}><IcoBack/></span>
          {open?'Hide':'Show'} {linked} evaluation{linked===1?'':'s'}
        </button>}
        {receipt?.run_id&&!run&&<p className="mt-1 text-xs text-amber-200">Associated run not loaded.</p>}
      </th>
      <td className="p-2.5"><span className={`inline-flex rounded-md border px-2 py-1 text-xs font-medium ${statusClass}`}>{attempt.label}</span></td>
      <td className="p-2.5 min-w-36">
        {run?<><p className="text-sm text-gray-200">{run.progress.completed+(run.continuation?.source_epoch??0)} / {run.progress.total+(run.continuation?.source_epoch??0)}{attempt.kind==='evaluation'?' evaluation steps':attempt.kind==='training'?' epochs':''}</p>
          {!!run.progress?.total&&<div className="h-1.5 rounded-full bg-gray-800 mt-2 overflow-hidden"><div className={`h-full rounded-full ${run.state==='SUCCEEDED'?'bg-emerald-500':'bg-sky-500'}`} style={{width:`${Math.min(100,Math.max(0,100*run.progress.completed/run.progress.total))}%`}}/></div>}
          {attempt.kind==='evaluation'&&run.state==='RUNNING'&&<p className="mt-2 text-xs text-gray-400">
            {run.progress.completed===0?'Verifying inputs and loading the model':run.progress.completed===run.progress.total?'Verifying retained evidence':'Evaluating the selected dataset'}</p>}
          {run.error&&<p className="mt-2 text-xs text-rose-300 break-words">{describe(run.error.code)}</p>}
        </>:receipt?.preparation?<p className="text-sm text-gray-300">{receipt.preparation.completed} of {receipt.preparation.total} dataset files processed</p>:
          receipt?.epochs?<p className="text-sm text-gray-400">{receipt.epochs} planned epochs</p>:<p className="text-xs text-gray-500">—</p>}
        {!run&&receipt?.error&&<p className="mt-2 text-xs text-rose-300 break-words">{describe(receipt.error)}</p>}
      </td>
      <td className="p-2.5 min-w-48">
        {contextOnly?<p className="text-xs text-gray-400">Context only · change filters to manage this attempt.</p>:
          mode==='archived'?<p className="text-xs text-gray-500">Retained for provenance. Restore to use recovery actions.</p>:
          <div className="flex flex-col items-start gap-2">
            {run&&activeStates.includes(run.state)&&attempt.kind==='training'&&run.run_id!==monitored?.run_id&&
              <button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" onClick={()=>follow(run.run_id)}>Open live monitor</button>}
            {run?.state==='SUCCEEDED'&&run.result?.kind==='ultralytics_train_v1'&&<button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" onClick={()=>showResult(run)}>View verified results</button>}
            {run?.resume_candidate&&attempt.kind==='training'&&!historyStale&&<Link className="btn-secondary text-xs min-h-8 px-2.5 py-1" to={`/trainer?view=new&resume=${run.run_id}`}>Resume training</Link>}
            {run?.continuation&&<Link className="text-xs text-blue-300 underline" to={`/trainer?view=runs&run=${run.continuation.source_run_id}`}>Source phase</Link>}
            {choice&&canClearArtifacts(choice)&&<button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1"
              disabled={busy||reviewing||historyStale||activeWork||!!pendingDeletion.length} onClick={()=>void beginArtifactCleanup([choice])}>Clear artifacts</button>}
            {run&&run.execution_kind==='ultralytics_train_v1'&&['CREATED','STARTING','RUNNING'].includes(run.state)&&run.run_id!==monitored?.run_id&&
              <button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={busy||reviewing||historyStale} onClick={()=>void cancel(run)}>Cancel run</button>}
            {receipt?.run_id&&!run&&<button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" onClick={()=>follow(receipt.run_id!)}>Find associated run</button>}
            {!run&&receipt?.prepare_only&&<Link className="btn-secondary text-xs min-h-8 px-2.5 py-1" to={`/trainer?view=new&submission=${receipt.submission_id}`}>
              {receipt.status==='preparation_ready'?'Open ready setup':receipt.status==='failed'?'Retry or edit setup':'Open experiment'}
            </Link>}
            {!run&&receipt?.kind==='training'&&!receipt.prepare_only&&['preparation_ready','preparation_unverified'].includes(receipt.status)&&
              <button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={busy||reviewing||historyStale}
                onClick={()=>void receiptAction(receipt,receipt.status==='preparation_ready'?'launch':'resume')}>
                {receipt.status==='preparation_ready'?'Start prepared training':'Resume dataset preparation'}
              </button>}
            {!run&&receipt?.status==='preparing'&&<button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={busy||reviewing||historyStale} onClick={()=>void receiptAction(receipt,'cancel')}>Cancel preparation</button>}
            {receipt&&['preparation_unverified','run_associated'].includes(receipt.status)&&<button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1"
              disabled={busy||reviewing||historyStale} onClick={()=>void receiptAction(receipt,'recover')}>{receipt.status==='run_associated'?'Cancel unstarted run':'Record interrupted preparation'}</button>}
            {choice?.setup&&<button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={busy||reviewing} onClick={()=>begin([choice])}>Discard setup</button>}
            {run&&scope&&run.execution_kind==='ultralytics_train_v1'&&run.state!=='SUCCEEDED'&&!run.recovery_checkpoint?.cessation_recorded&&<RunRecovery key={`recovery-${run.revision}`} scope={scope} run={run}/>}
            {run&&scope&&!busy&&!reviewing&&!historyStale&&run.run_id!==monitored?.run_id&&<TrainerRetry key={`retry-${run.revision}`} scope={scope} run={run} follow={follow} onChanged={reload}/>}

            {receipt?.preparation_retry_of&&(removedReceipts.has(receipt.preparation_retry_of)?
              <p className="text-xs text-gray-500">Previous preparation deleted</p>:
              <Link className="text-xs text-gray-400 hover:text-gray-100" to={`/trainer?view=new&submission=${receipt.preparation_retry_of}`}>Open previous preparation</Link>)}
            {run?.retry_of&&(removedRuns.has(run.retry_of)?
              <p className="text-xs text-gray-500">Previous run deleted</p>:
              <button type="button" className="text-xs text-gray-400 hover:text-gray-100" onClick={()=>follow(run.retry_of!)}>Open previous run</button>)}
          </div>}
      </td>
    </tr>
  }

  const historyVisible=!!archive||!!archiveError||!!receiptError||!!scopeError
  return <section className="min-w-0 space-y-3" aria-label="Trainer history">
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div><h2 className="text-xl font-semibold text-gray-100">Training &amp; evaluation history</h2>
        <p className="mt-1 text-sm text-gray-400">Training experiments with linked attempts and checkpoint evaluations.</p></div>
      <TrainerRefreshButton disabled={busy||reviewing} onRefresh={reload}/>
    </header>
    {historyStale&&runs&&<p role="status" className="text-xs text-gray-400">Previously loaded history · {runLoading?'checking for changes…':'refresh before changing attempts'}</p>}
    {[scopeError,runError,receiptError,archiveError].filter(Boolean).map(error=><p key={error} role="status" className="text-sm text-amber-200">{error}</p>)}
    {message&&<p role="status" className="rounded-lg border border-gray-700 bg-gray-900 p-3 text-sm text-gray-200">{message}</p>}
    {scope&&monitored&&<LocalTrainingPanel key={monitored.run_id} scope={scope} id={monitored.run_id} onFollow={follow} onResults={showResult}/>}
    {unconfirmed.length>0&&<section className="panel space-y-3 p-4" aria-label="Unconfirmed requests">
      <h3 className="font-medium text-gray-100">Unconfirmed requests</h3>
      <p className="text-xs text-gray-400">Recover the original request before starting another operation. These requests cannot be removed from history.</p>
      {unconfirmed.map(operation=><div key={operation.intent.submission_id} className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-gray-800 p-3">
        <div><p className="text-sm text-gray-200">{operation.kind==='evaluation'?'Evaluation request':'Training request'}</p>
          <p className="text-xs text-gray-500 break-all">{operation.intent.submission_id}</p></div>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={busy||reviewing||historyStale} onClick={()=>void resolve(operation,false)}>Check saved receipt</button>
          <button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={busy||reviewing||historyStale} onClick={()=>void resolve(operation,true)}>Resend original request</button>
        </div>
      </div>)}
    </section>}
    <section className="panel min-w-0 p-3 space-y-2" aria-label="Experiments">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
        {([['Experiments',counts.current],['Completed',counts.completed],['Evaluations',counts.evaluations],['Setup / executing',counts.active],['Needs attention',counts.attention]] as const).map(([label,count])=>
          <div key={label} className="flex flex-wrap items-center justify-between gap-1.5 rounded-md border border-gray-800 bg-gray-950/40 px-2.5 py-2">
            <p className="text-xs text-gray-400">{label}</p><p className="text-lg font-semibold tabular-nums text-gray-100">{historyVisible?count:'—'}</p>
          </div>)}
      </div>
      <div role="group" aria-label="History toolbar" className="flex flex-wrap items-center justify-between gap-2 border-y border-gray-800 py-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-xs text-gray-300"><input type="checkbox" className="accent-sky-500"
            checked={choices.length>0&&choices.slice(0,50).every(choice=>validSelected.some(item=>item.key===choice.key))}
            disabled={!choices.length||busy||reviewing||!!pendingDeletion.length}
            onChange={event=>setSelected(event.target.checked?choices.slice(0,50):[])}/>Select eligible</label>
          <button type="button" className="btn-secondary min-h-8 px-2.5 py-1 text-xs"
            disabled={!validSelected.length||busy||reviewing||selectedStale||!!pendingDeletion.length}
            onClick={()=>begin(validSelected)}>{mode==='archived'?'Restore':'Archive'} selected ({validSelected.length})</button>
          <button type="button" className="min-h-8 rounded-md border border-rose-700/70 px-2.5 py-1 text-xs font-medium text-rose-300 hover:bg-rose-950/40 disabled:opacity-40"
            disabled={!validSelected.length||busy||reviewing||selectedStale||!!pendingDeletion.length||validSelected.some(choice=>!!choice.setup)}
            title={validSelected.some(choice=>choice.setup)?'Discard and archive unstarted setups before permanent deletion':'Review permanent deletion of selected terminal attempts'}
            onClick={()=>void beginDeletion(validSelected.map(choice=>choice.entry),validSelected.map(choice=>choice.name))}>
            Delete selected ({validSelected.length})
          </button>
          {combined?.artifact_cleanup_version===1&&<button type="button" className="btn-secondary min-h-8 px-2.5 py-1 text-xs"
            disabled={!validSelected.length||busy||reviewing||selectedStale||historyStale||activeWork||!!pendingDeletion.length||!validSelected.every(canClearArtifacts)}
            title="Preview redundant input copies and caches for selected successful runs"
            onClick={()=>void beginArtifactCleanup(validSelected)}>Clear artifacts ({validSelected.length})</button>}
          {!!selected.length&&<button type="button" className="min-h-8 px-1 text-xs text-gray-400 hover:text-gray-100" disabled={busy||reviewing}
            onClick={()=>setSelected([])}>Clear</button>}
        </div>
        <div className="ml-auto flex min-w-0 max-w-full flex-wrap items-center justify-end gap-2">
          <div role="group" aria-label="History view" className="flex rounded-md border border-gray-700 bg-gray-950/40 p-0.5">
            <button type="button" aria-pressed={mode==='current'} className={`min-h-8 rounded px-2.5 text-xs font-medium ${mode==='current'?'bg-blue-600 text-white':'text-gray-300 hover:bg-gray-800'}`}
              disabled={busy||reviewing} onClick={()=>changeMode('current')}>Current</button>
            <button type="button" aria-pressed={mode==='archived'} className={`min-h-8 rounded px-2.5 text-xs font-medium ${mode==='archived'?'bg-blue-600 text-white':'text-gray-300 hover:bg-gray-800'}`}
              disabled={busy||reviewing||!archive||!!archiveError} onClick={()=>changeMode('archived')}>Archived ({archiveEntries.length})</button>
          </div>
          <label className="sr-only" htmlFor="trainer-history-search">Search history</label>
          <input id="trainer-history-search" type="search" placeholder="Search name, model or ID" className="min-h-8 w-48 max-w-full rounded-md border border-gray-700 bg-gray-950 px-2.5 py-1 text-xs text-gray-100"
            disabled={busy||reviewing} value={search} onChange={event=>{setSearch(event.target.value);setSelected([])}}/>
          <label className="sr-only" htmlFor="trainer-history-filter">Filter history status</label>
          <select id="trainer-history-filter" className="min-h-8 max-w-full rounded-md border border-gray-700 bg-gray-950 px-2.5 py-1 text-xs"
            disabled={busy||reviewing} value={filter} onChange={event=>{setFilter(event.target.value);setSelected([])}}>
            <option value="">All statuses</option><option value="completed">Completed</option><option value="setup">Setup</option>
            <option value="execution">Executing</option><option value="unsuccessful">Failed / cancelled</option><option value="recovery">Recovery required</option>
          </select>
        </div>
        {selectedStale&&<p role="status" className="w-full text-xs text-amber-200">A selected attempt changed. Clear the selection and review its current state.</p>}
        {validSelected.some(choice=>choice.setup)&&<p className="w-full text-xs text-gray-400">Archive discards a verified unstarted setup first. Permanently delete it from Archived afterward.</p>}
      </div>
      {mode==='current'&&draft&&<div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-gray-700 bg-gray-950/40 p-3">
        <div><p className="font-medium text-gray-100">{draft.name}</p><p className="text-xs text-gray-500">Unsent browser draft</p></div>
        <div className="flex gap-2"><Link className="btn-secondary text-xs min-h-8 px-2.5 py-1" to="/trainer?view=new">Continue draft</Link>
          <button type="button" className="btn-secondary text-xs min-h-8 px-2.5 py-1" disabled={busy||reviewing} onClick={deleteDraft}>Delete draft</button></div>
      </div>}
      {!!pendingDeletion.length&&<section aria-label="Interrupted deletion" className="rounded-lg border border-amber-700/60 bg-amber-950/20 p-3 space-y-2">
        <h3 className="font-semibold">Deletion requires completion</h3>
        <p className="text-sm text-gray-300">{pendingDeletion.length} attempt(s) have an irreversible deletion record. They cannot be restored or retried. Preview the remaining files before continuing.</p>
        <button type="button" className="btn-secondary min-h-8 px-2.5 py-1 text-xs" disabled={busy||reviewing||!!archiveError}
          onClick={()=>void beginDeletion(pendingDeletion,pendingDeletion.map(entry=>short(entry.id)))}>Resume deletion</button>
      </section>}
      {artifactReview&&<section aria-label="Confirm artifact cleanup" className="rounded-lg border border-sky-700/60 bg-gray-950/40 p-4 space-y-3">
        <h3 className="font-semibold">Clear redundant artifacts?</h3>
        <p className="text-sm text-gray-300">Remove redundant run input copies and temporary caches. This does not delete the experiment.</p>
        <ul className="max-h-28 overflow-auto text-xs text-gray-300 space-y-1">
          {artifactReview.names.map((name,index)=><li key={index}>{name}</li>)}
        </ul>
        <p className="text-xs text-gray-400">Preserved: best and last weights, results, metrics, charts, settings, logs, provenance, frozen snapshots, evaluation inputs and datasets needed by retained runs.</p>
        {!!artifactReview.preview.blockers.length?<div className="rounded-md border border-amber-700/50 p-2 text-sm text-amber-200">
          <p className="font-medium">Cleanup is blocked</p>
          {artifactReview.preview.blockers.map((blocker,index)=><p key={index}>{deletionBlockers[blocker.code]??describe(blocker.code)} · {short(blocker.id)}</p>)}
        </div>:<>
          <p className="font-medium text-sm tabular-nums">{logicalSize(artifactReview.preview.reclaimable_bytes)} reclaimable</p>
          {artifactReview.preview.resources.map(resource=><p key={resource.run_id} className="text-xs text-gray-300">
            Run {short(resource.run_id)} · {resource.files} files · {logicalSize(resource.logical_bytes)}{resource.state==='cleared'?' · Already cleared':''}</p>)}
          {!artifactReview.preview.preview_token&&<p className="text-sm text-gray-400">No redundant artifacts remain.</p>}
        </>}
        <p className="text-xs text-gray-500">Sizes are logical bytes. Actual filesystem space recovered can differ.</p>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn-primary min-h-9 text-xs" disabled={busy||!artifactReview.preview.preview_token||!!artifactReview.preview.blockers.length||archive?.revision!==artifactReview.preview.expected_revision}
            onClick={()=>void confirmArtifactCleanup()}>{cleaning?'Clearing…':'Clear artifacts'}</button>
          <button type="button" className="btn-secondary min-h-9 text-xs" disabled={busy} onClick={()=>setArtifactReview(null)}>Cancel</button>
        </div>
      </section>}
      {deletionReview&&<section aria-label="Confirm permanent deletion" className="rounded-lg border border-rose-700/60 bg-gray-950/40 p-3 space-y-2">
        <h3 className="font-semibold text-rose-200">Permanently delete selected attempts?</h3>
        <p className="text-sm text-gray-300">This removes selected attempts from history and the model library and deletes their verified run-owned files and eligible unreferenced prepared datasets. This cannot be undone. Unselected previous attempts are retained.</p>
        <ul className="max-h-28 overflow-auto text-xs text-gray-300 space-y-1">
          {deletionReview.names.map((name,index)=><li key={index}>{name}</li>)}
        </ul>
        {!!deletionReview.preview.blockers.length?<div className="rounded-md border border-amber-700/50 p-2 text-sm text-amber-200">
          <p className="font-medium">Deletion is blocked</p>
          {deletionReview.preview.blockers.map(blocker=><p key={blocker.code+blocker.id} className="mt-1 break-all">
            {deletionBlockers[blocker.code]??blocker.code.replace(/_/g,' ')} · {short(blocker.id)}</p>)}
        </div>:<>
          <p className="font-medium text-sm tabular-nums">{logicalSize(deletionReview.preview.reclaimable_bytes)} of verified generated files to remove.</p>
          {deletionReview.preview.resources.map(resource=><p key={resource.run_id} className="text-xs text-gray-300">
            Run {short(resource.run_id)} · {resource.files} files · {resource.checkpoint_files} checkpoint files · {logicalSize(resource.logical_bytes)}</p>)}
          {deletionReview.preview.publications?.map(resource=><p key={resource.publication_id} className="text-xs text-gray-300">
            Unreferenced dataset {short(resource.publication_id)} · {resource.files} files · {logicalSize(resource.logical_bytes)}</p>)}
        </>}
        <p className="text-xs text-gray-400">Datasets with retained references, frozen snapshots, registered models and immutable operation commitments remain protected. Sizes are logical bytes, not guaranteed filesystem free space.</p>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="min-h-9 rounded-md bg-rose-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-600 disabled:opacity-40"
            disabled={busy||!deletionReview.preview.preview_token||!!deletionReview.preview.blockers.length||archive?.revision!==deletionReview.preview.expected_revision}
            onClick={()=>void confirmDeletion()}>{cleaning?'Deleting…':'Permanently delete'}</button>
          <button type="button" className="btn-secondary min-h-9 text-xs" disabled={busy} onClick={()=>setDeletionReview(null)}>Cancel</button>
        </div>
      </section>}
      {review&&<section aria-label="Confirm history cleanup" className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-4 space-y-3">
        <h3 className="font-semibold text-gray-100">{review.operation==='archive'?'Confirm archive':'Confirm restore'}</h3>
        <p className="text-sm text-gray-300">{review.choices.length} selected attempt{review.choices.length===1?'':'s'} will be {review.operation==='archive'?'archived':'restored'}.
          {review.choices.some(item=>item.setup)&&` Includes ${review.choices.filter(item=>item.setup).length} unstarted setup(s), which will be cancelled only after ownership and revision checks.`}</p>
        <p className="text-xs text-gray-400">No files will be deleted. Receipts, runs and scientific evidence remain intact. Use <Link className="text-blue-300 underline" to="/trainer?view=storage">Manage storage</Link> for reference-checked disk reclamation.</p>
        <ul className="max-h-40 overflow-auto space-y-1 text-xs text-gray-300">{review.choices.map(item=><li key={item.key}>{item.name} · {short(item.entry.id)}{item.setup?' · discard setup':''}</li>)}</ul>
        <div className="flex flex-wrap gap-2"><button type="button" className="btn-primary min-h-9 text-xs" disabled={busy||archive?.revision!==review.revision}
          onClick={()=>void confirm()}>{cleaning?'Applying…':review.operation==='archive'?'Confirm archive':'Confirm restore'}</button>
          <button type="button" className="btn-secondary min-h-9 text-xs" disabled={busy} onClick={()=>setReview(null)}>Cancel</button></div>
      </section>}
      {!historyVisible||(!runs&&!receipts&&!scopeError&&!runError&&!receiptError)?<p role="status" className="py-4 text-sm text-gray-400">Loading experiment history…</p>:
        !visibleGroups.length&&!unmatched.length?<p className="py-4 text-sm text-gray-400">{mode==='archived'?'No archived attempts to display.':search||filter?'No matching experiments.':'No current experiments to display.'}</p>:
          <div className="min-w-0 overflow-x-auto rounded-lg border border-gray-800 [container-type:inline-size] [--history-min-width:790px]">
            <table className="w-full min-w-[var(--history-min-width)] table-fixed text-sm text-left">
              <HistoryColumns/>
              <thead className="bg-gray-900 text-xs text-gray-400"><tr>
                <th scope="col" className="p-2.5 w-10"><span className="sr-only">Select</span></th>
                {['Experiment / attempt','Status','Progress / details','Actions'].map(label=><th key={label} scope="col" className="p-2.5 font-medium">{label}</th>)}
              </tr></thead>
              <tbody>
                {displayGroups.map(({parent,children})=><Fragment key={parent.attempt.key}>
                  {row(parent)}
                  {!!children.length&&<tr id={`history-evaluations-${parent.attempt.run?.run_id}`} aria-label={`Evaluation group for ${parent.name}`}>
                    <td colSpan={5} className="relative pb-3 pl-20 pr-4">
                      <span aria-hidden="true" className="absolute left-12 top-0 h-5 w-8 rounded-bl-md border-b border-l border-gray-600"/>
                      <div className="overflow-hidden rounded-lg border border-gray-700 bg-gray-950/60">
                        <table aria-label={`Evaluations for ${parent.name}${parent.previous?' · previous attempt '+short(parent.attempt.run!.run_id):''}`} className="w-full table-fixed text-left text-sm">
                          <caption className="border-b border-gray-800 bg-gray-900/70 px-3 py-2 text-left text-xs font-medium text-gray-300">Linked evaluations <span className="ml-1 font-normal text-gray-400">({children.length})</span></caption>
                          <HistoryColumns nested/>
                          <thead className="sr-only"><tr><th scope="col">Select</th><th scope="col">Evaluation</th><th scope="col">Status</th><th scope="col">Progress / details</th><th scope="col">Actions</th></tr></thead>
                          <tbody>{children.map(row)}</tbody>
                        </table>
                      </div>
                    </td>
                  </tr>}
                </Fragment>)}
                {unmatched.map(entry=>{
                  const key='archived:'+archiveKey(entry),choice=choices.find(item=>item.key===key)
                  return <tr key={key} className="border-t border-gray-800">
                    <td className="p-2.5"><input type="checkbox" aria-label={`Select archived ${short(entry.id)}`} checked={selected.some(item=>item.key===key)}
                      disabled={!choice||busy||reviewing} onChange={event=>choice&&toggle(choice,event.target.checked)}/></td>
                    <th scope="row" className="p-2.5 font-normal">Retained {entry.kind} <code className="block text-xs text-gray-500">{short(entry.id)}</code></th>
                    <td className="p-2.5 text-xs">Archived</td><td className="p-2.5 text-xs text-gray-500">Original attempt not loaded or changed</td>
                    <td className="p-2.5 text-xs text-gray-400">Select to restore its history visibility.</td>
                  </tr>
                })}
              </tbody>
            </table>
          </div>}
      {(moreRuns||moreReceipts)&&<div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-gray-500">Counts and filters describe loaded history. Load older attempts as needed.</p>
        <button type="button" className="btn-secondary text-sm" disabled={busy||runLoading||receiptLoading||reviewing}
          onClick={()=>{if(moreRuns)setRunPages(value=>value+1);if(moreReceipts)setReceiptPages(value=>value+1)}}>Load more history</button>
      </div>}
    </section>
  </section>
}
