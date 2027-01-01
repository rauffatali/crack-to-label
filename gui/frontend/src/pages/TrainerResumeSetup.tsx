import {useEffect,useRef,useState,type FormEvent} from 'react'
import {Link,useNavigate,useLocation} from 'react-router-dom'
import {api,type TrainerCapabilities,type TrainerResumeOptions,type TrainerResumeSelection} from '../api/client'
import {pendingTrainerOperations,reserveTrainerOperation} from '../api/trainerPending'
import {labelDevice} from '../components/trainer/computeLabels'

const runIdPattern=/^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/
const short=(value:string)=>value.slice(0,12)
const countImages=(count:number,label:string)=>`${count} ${label} ${count===1?'image':'images'}`
export default function TrainerResumeSetup({runId}:{runId:string}) {
  const navigate=useNavigate()
  const location=useLocation()
  const [cap,setCap]=useState<TrainerCapabilities|null>(null)
  const [options,setOptions]=useState<TrainerResumeOptions|null>(null)
  const [name,setName]=useState('')
  const [description,setDescription]=useState('')
  const [epochs,setEpochs]=useState(1)
  const [choice,setChoice]=useState('original')
  const [loading,setLoading]=useState(true)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [revision,setRevision]=useState(0)
  const submitting=useRef(false)
  const heading=useRef<HTMLHeadingElement>(null)
  useEffect(()=>{heading.current?.focus()},[])
  useEffect(()=>{
    const request=new AbortController()
    setLoading(true);setError('');setOptions(null);setCap(null)
    async function load(){
      try {
        if(!runIdPattern.test(runId))throw new Error('Invalid run identity')
        const current=await api.getTrainerCapabilities(undefined,request.signal)
        const pending=pendingTrainerOperations(current.project_scope).find(item=>
          item.kind==='training'&&(item.intent.resume_source as TrainerResumeSelection|undefined)?.source_run_id===runId)
        if(request.signal.aborted)return
        if(pending){navigate('/trainer?view=new&submission='+pending.intent.submission_id,{replace:true});return}
        const value=await api.getTrainerResumeOptions(current,runId,request.signal)
        if(request.signal.aborted)return
        setCap(current);setOptions(value)
        setName(((value.experiment_name??'Training run')+' - continuation').slice(0,80))
        setEpochs(value.source.source_target_epoch===undefined?Math.min(10,value.max_additional_epochs):value.max_additional_epochs)
        setChoice('original')
        const edit=location.state?.trainerResumeEdit
        if(edit?.project_scope===current.project_scope&&edit.resume_source?.source_run_id===runId&&
          (edit.resume_source.source_output_sha256??edit.resume_source.source_recovery_sha256)===(value.source.source_output_sha256??value.source.source_recovery_sha256)){
          if(typeof edit.experiment_name==='string')setName(edit.experiment_name.slice(0,80))
          if(typeof edit.experiment_description==='string')setDescription(edit.experiment_description.slice(0,500))
          if(value.source.source_target_epoch===undefined&&Number.isInteger(edit.epochs)&&edit.epochs>=1&&edit.epochs<=value.max_additional_epochs)setEpochs(edit.epochs)
          const index=value.expansions.findIndex(item=>item.source_partition_id===edit.resume_source.source_partition_id&&item.target_partition_id===edit.resume_source.target_partition_id)
          if(index>=0)setChoice(String(index))
        }
      } catch {
        if(!request.signal.aborted)setError('Resume training is unavailable. The retained native checkpoint, source identity or worker cessation could not be verified. Refresh or inspect the source run.')
      } finally {if(!request.signal.aborted)setLoading(false)}
    }
    void load()
    return()=>request.abort()
  },[runId,revision,navigate,location.state])
  const interrupted=options?.source.source_target_epoch!==undefined
  const expansion=choice==='original'?undefined:options?.expansions[Number(choice)]
  const population=expansion??options?.original
  const deviceAvailable=!!cap&&!!options&&cap.framework_available&&
    cap.profiles['trusted-local-v1']?.includes(options.configuration.device)
  const valid=!!options&&!!population&&!!cap&&!!deviceAvailable&&name.trim().length>0&&
    Number.isInteger(epochs)&&epochs>=1&&epochs<=options.max_additional_epochs&&
    (!interrupted||epochs===options.max_additional_epochs&&choice==='original')&&
    (choice==='original'||!!expansion)
  async function prepare(event:FormEvent){
    event.preventDefault()
    if(!valid||!cap||!options||!population||submitting.current)return
    submitting.current=true;setBusy(true);setError('')
    let reserved:string|undefined
    try{
      const current=await api.getTrainerCapabilities()
      if(current.project_scope!==cap.project_scope||!current.profiles['trusted-local-v1']?.includes(options.configuration.device))
        throw new Error('Project or device changed')
      const source=options.source
      const selection:TrainerResumeSelection=source.source_recovery_sha256
        ? {source_run_id:runId,source_recovery_sha256:source.source_recovery_sha256}
        : {source_run_id:runId,source_output_sha256:source.source_output_sha256!,
          ...(expansion?{source_partition_id:expansion.source_partition_id,target_partition_id:expansion.target_partition_id}:{})}
      const operation=reserveTrainerOperation(cap.project_scope,'training',{
        ...options.configuration,submission_id:crypto.randomUUID().replace(/-/g,''),prepare_only:true,
        experiment_name:name.trim(),...(description.trim()?{experiment_description:description.trim()}:{}),
        snapshot_id:population.snapshot_id,split:population.split,resume_source:selection,epochs})
      reserved=operation.intent.submission_id
      const receipt=await api.recoverTrainerOperation(current,operation,true)
      navigate('/trainer?view=new&submission='+receipt.submission_id,{replace:true})
    }catch{
      if(reserved)navigate('/trainer?view=new&submission='+reserved,{replace:true})
      else setError('The request could not be prepared. Resolve any unconfirmed request in Training runs or refresh the source and device.')
    }finally{submitting.current=false;setBusy(false)}
  }
  return <section className="panel min-w-0 space-y-4 p-4 sm:p-5" aria-label="Resume training setup">
    <header className="flex flex-wrap items-start justify-between gap-3 border-b border-gray-700 pb-4">
      <div className="min-w-0">
        <h2 ref={heading} tabIndex={-1} className="text-xl font-semibold outline-none">Resume training</h2>
        <p className="mt-1 text-sm text-gray-400">Continue the retained native training state in a new experiment. Registration is not required.</p>
      </div>
      <Link className="btn-secondary min-h-9" to={interrupted?'/trainer?view=runs&run='+runId:'/trainer?view=results&run='+runId}>Source run</Link>
    </header>
    {loading&&<p role="status" className="text-sm text-gray-300">Verifying source checkpoint and continuation options...</p>}
    {error&&<div role="alert" className="space-y-2 rounded-md border border-amber-800/60 p-3 text-sm text-amber-200">
      <p>{error}</p><button type="button" className="btn-secondary" disabled={busy||loading} onClick={()=>setRevision(x=>x+1)}>Refresh</button>
    </div>}
    {options&&population&&cap&&<form onSubmit={prepare} className="space-y-4">
      <section className="space-y-3 rounded-md border border-gray-700 bg-gray-900/50 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div><p className="text-xs text-gray-400">Verified source experiment</p><h3 className="break-words font-semibold">{options.experiment_name??short(runId)}</h3></div>
          <span className="rounded-md border border-emerald-700/60 px-2 py-1 text-xs text-emerald-200">{interrupted?'Recovery checkpoint verified':'Native checkpoint verified'}</span>
        </div>
        <dl className="grid grid-cols-2 gap-3 text-sm lg:grid-cols-4">
          <div><dt className="text-xs text-gray-400">Model</dt><dd>{options.configuration.model}</dd></div>
          <div><dt className="text-xs text-gray-400">Compute</dt><dd className="break-words">{labelDevice(options.configuration.device,cap.devices)}</dd></div>
          <div><dt className="text-xs text-gray-400">Completed checkpoint epoch</dt><dd className="tabular-nums">{options.source.source_epoch}</dd></div>
          <div><dt className="text-xs text-gray-400">Batch / seed</dt><dd>{options.configuration.batch_size} / {options.configuration.training_seed}</dd></div>
        </dl>
        <details className="text-sm"><summary className="cursor-pointer text-gray-300">Inherited settings and checkpoint identity</summary>
          <p className="mt-2 text-xs text-gray-400">Model, device, task, class order, batch, seed and scientific settings are locked.</p>
          <dl className="mt-2 grid gap-2 sm:grid-cols-2">
            {Object.entries(options.configuration.research_settings??{}).map(([key,value])=><div key={key}><dt className="text-xs text-gray-400">{key}</dt><dd>{String(value)}</dd></div>)}
            {!options.configuration.research_settings&&<p className="text-sm">Original local research recipe</p>}
          </dl>
          <p className="mt-2 text-xs text-gray-400">Resume checkpoint SHA-256</p><code className="block break-all text-xs">{options.source.checkpoint_sha256}</code>
        </details>
      </section>
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="space-y-3 rounded-md border border-gray-700 p-4">
          <h3 className="font-semibold">Continuation phase</h3>
          <label className="block text-sm">Experiment name<input className="input mt-1 block w-full" required maxLength={80} value={name} disabled={busy} onChange={e=>setName(e.target.value)}/></label>
          <label className="block text-sm">Description (optional)<textarea className="input mt-1 block w-full" rows={2} maxLength={500} value={description} disabled={busy} onChange={e=>setDescription(e.target.value)}/></label>
          <label className="block text-sm">Additional epochs<input className="input mt-1 block w-full" type="number" min={1} max={options.max_additional_epochs} required disabled={busy||interrupted} value={Number.isFinite(epochs)?epochs:''} onChange={e=>setEpochs(e.target.valueAsNumber)}/></label>
          <div className="rounded-md bg-gray-800/60 p-3 text-sm">
            <p className="text-base font-semibold tabular-nums">{Number.isInteger(epochs)&&epochs>=1?options.source.source_epoch+epochs:options.source.source_epoch} cumulative epochs</p>
            <p className="mt-1 text-xs text-gray-400">{interrupted?'Complete the original remaining epoch target.':'The new phase runs only the additional epochs.'} Optimizer, EMA and scaler state are restored. The learning-rate schedule is reconstructed for the target.</p>
          </div>
        </section>
        <section className="space-y-3 rounded-md border border-gray-700 p-4">
          <h3 className="font-semibold">Training population</h3>
          <label className="block text-sm">Training dataset<select aria-label="Training dataset" className="input mt-1 block w-full" value={choice} disabled={busy||interrupted} onChange={e=>setChoice(e.target.value)}>
            <option value="original">Original sealed dataset</option>
            {options.expansions.map((item,i)=><option key={item.source_partition_id+item.target_partition_id} value={String(i)}>Expanded partition: +{item.added_train_count} train ({short(item.target_partition_id)})</option>)}
          </select></label>
          <dl className="grid grid-cols-2 gap-2 rounded-md bg-gray-800/50 p-3 text-sm">
            <div><dt className="text-xs text-gray-400">Training</dt><dd className="font-medium">{countImages(population.split.train_member_ids.length,'training')}</dd></div>
            <div><dt className="text-xs text-gray-400">Validation</dt><dd className="font-medium">{countImages(population.split.validation_member_ids.length,'validation')}</dd></div>
            {expansion&&<div className="col-span-full text-gray-300">+{expansion.added_train_count} new training images; {expansion.test_count} held-out test image IDs match.</div>}
          </dl>
          <p className="text-xs leading-5 text-gray-400">{interrupted?'Interrupted recovery uses the original dataset only.':expansion?'This frozen partition matches the original membership roles. Preparation will verify the sealed bytes, annotations, classes and holdout before launch.':'Use the same immutable train and validation split, or choose a reviewed frozen partition that adds training images.'}</p>
          {!interrupted&&options.expansions.length===0&&<p className="text-sm text-gray-300">No matching expanded frozen partition is available. <Link className="text-blue-300 underline" to="/trainer?view=new">Review and freeze a dataset in the training setup.</Link></p>}
          <details className="text-xs text-gray-400"><summary className="cursor-pointer">Snapshot and partition identities</summary><code className="mt-2 block break-all">{population.snapshot_id}</code>{expansion&&<code className="block break-all">{expansion.source_partition_id} / {expansion.target_partition_id}</code>}</details>
        </section>
      </div>
      {!deviceAvailable&&<p role="alert" className="text-sm text-amber-200">The original execution device is not available. Resume training cannot substitute another device.</p>}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-gray-700 pt-4">
        <p className="max-w-xl text-xs text-gray-400">Preparation verifies the immutable request. Training begins only when you explicitly choose Start training.</p>
        <button className="btn-primary min-h-11" type="submit" disabled={!valid||busy}>{busy?'Preparing request...':'Prepare training'}</button>
      </div>
    </form>}
  </section>
}
