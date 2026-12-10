import {useEffect,useId,useState} from 'react'
import type {TrainerPreparationActivity,TrainerSubmission,TrainerRun,TrainerLiveSample} from '../../api/client'
import {PreparationFailureDetails} from './TrainerPreparationFailure'

type State='pending'|'current'|'complete'|'paused'|'failed'|'cancelled'|'skipped'
type Phase={label:string;state:State;detail?:string;completed?:number;total?:number;progressLabel?:string}
export type PendingPreparation={stage:'snapshot'|'submit';startedAt:number;existingSnapshot:boolean}

function Elapsed({started,active,ended}:{started:number;active:boolean;ended?:number}){
  const [now,setNow]=useState(Date.now)
  useEffect(()=>{
    if(!active)return
    const timer=setInterval(()=>setNow(Date.now()),1000)
    return ()=>clearInterval(timer)
  },[active])
  const seconds=Math.max(0,Math.floor(((active?now:ended??started)-started)/1000))
  if(!Number.isFinite(seconds))return null
  const clock=[Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60].map(value=>String(value).padStart(2,'0')).join(':')
  return <span className="text-xs tabular-nums text-gray-400">Attempt elapsed {clock}</span>
}
const labels:Record<State,string>={pending:'Pending',current:'In progress',complete:'Complete',paused:'Paused',failed:'Failed',cancelled:'Cancelled',skipped:'Reused'}
const colors:Record<State,string>={pending:'text-gray-500',current:'text-blue-300',complete:'text-emerald-300',paused:'text-amber-200',failed:'text-red-300',cancelled:'text-amber-200',skipped:'text-emerald-300'}

function PhaseRows({phases,failure}:{phases:Phase[];failure?:TrainerSubmission}){
  const [expanded,setExpanded]=useState<number|null>(null)
  const panelId=useId()
  return <ol className="divide-y divide-gray-700/70" aria-label="Preparation phases">
    {phases.map((phase,index)=>{
      const measured=phase.total!==undefined&&phase.completed!==undefined&&phase.total>0
      const clickable=phase.state==='failed'&&failure!==undefined
      const open=clickable&&expanded===index
      const id=panelId+'-'+index
      const row=<>
        <span aria-hidden="true" className={'flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-current text-xs font-medium '+colors[phase.state]}>
          {phase.state==='complete'||phase.state==='skipped'?'\u2713':phase.state==='failed'?'!':index+1}
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-3">
            <span className="flex min-w-0 flex-1 flex-wrap items-baseline justify-between gap-x-3 gap-y-1 text-sm">
              <span className={phase.state==='pending'?'text-gray-400':'font-medium text-gray-100'}>{phase.label}</span>
              <span className={'text-xs tabular-nums '+colors[phase.state]}>{phase.detail&&['failed','paused','cancelled'].includes(phase.state)?labels[phase.state]+' - '+phase.detail:phase.detail??labels[phase.state]}</span>
            </span>
            {clickable&&<svg aria-hidden="true" viewBox="0 0 20 20" className={'h-4 w-4 shrink-0 text-gray-300 '+(open?'rotate-180':'')} fill="none" stroke="currentColor" strokeWidth="1.6"><path d="m5 7.5 5 5 5-5" strokeLinecap="round" strokeLinejoin="round"/></svg>}
          </span>
          {measured&&phase.state!=='complete'&&phase.state!=='skipped'&&<span className="mt-1.5 block"><progress aria-label={phase.progressLabel??phase.label} max={phase.total} value={phase.completed}
            className="block h-2 w-full overflow-hidden rounded-full accent-blue-500"/></span>}
          {!measured&&phase.state==='current'&&<span role="progressbar" aria-label={phase.progressLabel??phase.label}
            className="mt-1.5 block h-2 overflow-hidden rounded-full bg-gray-700"><span className="block h-full w-full rounded-full bg-blue-500/40 motion-safe:animate-pulse"/></span>}
        </span>
      </>
      // The badge and complete phase summary share one centered flex row.
      // Expanded diagnostics are supplementary content, not part of its height.
      return <li key={phase.label} className="py-2.5" aria-current={phase.state==='current'?'step':undefined}>
        {clickable?<button type="button" aria-expanded={open} aria-controls={open?id:undefined}
          className="flex w-full items-center gap-3 rounded text-left hover:bg-gray-800/70 focus-visible:outline focus-visible:outline-2 focus-visible:outline-blue-400"
          onClick={()=>setExpanded(open?null:index)}>
          {row}
        </button>:<div className="flex items-center gap-3">{row}</div>}
        {open&&failure&&<PreparationFailureDetails key={failure.submission_id} id={id} job={failure} phase={phase.label}/>}
      </li>
    })}
  </ol>
}

export function PendingPreparationProgress({pending}:{pending:PendingPreparation}){
  return <section aria-label="Preparation status" className="space-y-2 rounded-md border border-gray-700 bg-gray-900/50 p-4 sm:p-5">
    <header className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="font-semibold">Preparing training</h3><Elapsed started={pending.startedAt} active={true}/>
    </header>
    <PhaseRows phases={[
      {label:pending.existingSnapshot?'Use sealed dataset snapshot':'Create dataset snapshot',state:pending.stage==='snapshot'?'current':'complete',detail:pending.stage==='snapshot'?'Verifying and sealing selected inputs':'Snapshot selected'},
      {label:'Submit saved configuration',state:pending.stage==='submit'?'current':'pending'},
      {label:'Prepare training dataset',state:'pending'},
    ]}/>
    <p className="text-xs text-gray-400">Waiting for the backend. Training will not start automatically.</p>
  </section>
}

const stageIndex:Record<TrainerPreparationActivity['stage'],number>={checkpoint:1,configuration:1,resources:2,convert:3,publish:4,verify:5,reuse:5,ready:6,request:6,associate:7}
const stageNames=['Use sealed dataset snapshot','Verify checkpoint and training configuration','Check compute and storage resources','Prepare images and annotations','Publish prepared dataset','Verify dataset integrity']
function counter(completed:number,total:number,unit:string){
  return completed.toLocaleString()+' of '+total.toLocaleString()+' '+unit
}

export function PreparationPhases({job,launching}:{job:TrainerSubmission;launching:boolean}){
  const activity=job.preparation_activity
  const publication=job.preparation
  const ready=job.status==='preparation_ready'&&!launching
  const active=job.status==='preparing'||launching
  const launch=launching||activity?.mode==='launch'||activity?.stage==='request'||activity?.stage==='associate'
  const finished=Boolean(job.run_id)||ready
  const paused=job.status==='preparation_unverified'||job.status==='interrupted'||job.status==='requires_intervention'
  const current=activity?stageIndex[activity.stage]:publication?publication.phase==='ready'?5:4:1
  const status:State=active?'current':job.status==='failed'?'failed':job.status==='cancelled'?'cancelled':paused?'paused':'pending'
  // Before launch acknowledgement, the previous ready receipt is not a new
  // revalidation result. Display only the request in flight.
  if(launching)return <PhaseRows phases={[
    {label:'Prepared dataset',state:'complete',detail:'Verified before launch request'},
    {label:'Request training startup',state:'current'},
    {label:'Initialize training worker',state:'pending'},
  ]}/>
  // Legacy receipts have publication counts but no phase history. Do not
  // reconstruct completed substeps that were never recorded.
  const failure=job.status==='failed'&&!job.run_id?job:undefined
  if(!activity&&failure)return <PhaseRows key={job.submission_id} failure={failure} phases={[
    {label:'Preparation failure (phase not recorded)',state:'failed',
      detail:publication?counter(publication.completed,publication.total,'dataset files processed'):undefined}
  ]}/>
  if(!activity)return <>
    {publication?<PhaseRows phases={[{
      label:'Publish prepared dataset',state:finished?'complete':status,
      completed:publication.completed,total:publication.total,progressLabel:'Dataset preparation',
      detail:counter(publication.completed,publication.total,'dataset files processed')
    },{label:'Verify dataset integrity',state:finished?'complete':publication.completed===publication.total?status:'pending'}]}/>
    :<PhaseRows phases={[{label:'Waiting for preparation status',state:status}]}/>}
  </>
  if(ready&&activity.mode==='launch')return <>
    <PhaseRows phases={[{label:'Previously prepared dataset',state:'complete',detail:'Saved verified publication'},
      {label:'Training startup',state:'paused',detail:'Previous launch not completed'}]}/>
    <p className="text-xs text-gray-400">Start training to revalidate the inputs and launch a new worker.</p>
  </>
  const reuse=activity.reused||activity.stage==='reuse'
  const names=[...stageNames]
  names.push(launch?'Build verified execution request':'Finalize preparation')
  const phases:Phase[]=names.map((label,index)=>{
    let state:State=finished||index<current?'complete':index===current?status:'pending'
    let detail:string|undefined
    // A previously prepared publication can bypass materialization entirely.
    if(reuse&&index===3&&state==='complete')detail='Dataset inputs checked'
    if(reuse&&index===4){state=activity.reused?'skipped':'pending';detail=activity.reused?'Existing publication reused':'Existing publication selected'}
    if(index===5&&reuse)label='Verifying existing prepared dataset'
    if(index===1&&index===current)detail=activity.stage==='checkpoint'?'Checking checkpoint identity':'Validating settings and split'
    if(index===0&&state==='complete')detail='Snapshot selected'
    if(index===current&&activity.stage==='ready'&&active)detail='Finishing preparation'
    const measured=index===current&&activity.completed!==null&&activity.total!==null
    if(measured){
      return {label,state,detail:counter(activity.completed!,activity.total!,index===3?'images':'dataset files processed'),
        completed:activity.completed!,total:activity.total!,progressLabel:index===4?'Dataset preparation':label}
    }
    if(index===4&&!reuse&&publication&&state==='complete'){
      return {label,state,detail:counter(publication.completed,publication.total,'dataset files processed'),
        completed:publication.completed,total:publication.total,progressLabel:'Dataset preparation'}
    }
    return {label,state,detail}
  })
  if(launch)phases.push({label:'Create and associate training run',state:job.run_id?'complete':current===7?status:'pending'})
  return <>
    <div className="flex flex-wrap justify-between gap-2 text-xs text-gray-400">
      <span role="status">{active?('Phase '+Math.min(current+1,phases.length)+' of '+phases.length+' - '+(phases[current]?.label??'Completing preparation')):finished?'Recorded preparation': 'Last recorded phase'}</span>
      {!job.run_id&&<Elapsed started={Date.parse(activity.started_at)} active={active} ended={Date.parse(job.updated_at)}/>}
    </div>
    <PhaseRows key={job.submission_id} phases={phases} failure={failure}/>
    {activity.reused&&<p className="text-xs text-emerald-200">Existing prepared dataset verified and reused.</p>}
  </>
}

export function isTrainingStarting(run:TrainerRun,current:TrainerLiveSample|null|undefined){
  const started=run.state==='RUNNING'&&Boolean(current&&current.phase!=='initializing')
  return run.progress.completed===0&&!started&&['CREATED','STARTING','RUNNING'].includes(run.state)
}

export function TrainingStartupProgress({run,current,stale}:{run:TrainerRun;current:TrainerLiveSample|null|undefined;stale:boolean}){
  if(!isTrainingStarting(run,current))return null
  const admitted=run.state==='RUNNING'
  const state:State=stale||run.state==='CREATED'?'paused':'current'
  return <section aria-label="Training startup progress" className="space-y-2 rounded-md border border-gray-700 bg-gray-900/35 p-3">
    <div className="flex flex-wrap items-center justify-between gap-2"><h4 className="text-sm font-semibold">Training startup</h4><Elapsed started={Date.parse(run.created_at)} active={!stale} ended={Date.parse(run.updated_at??run.created_at)}/></div>
    <PhaseRows phases={[
      {label:'Associate verified training run',state:'complete'},
      {label:'Initialize training worker',state:admitted?'complete':state,detail:run.state==='CREATED'?'Waiting for launch':undefined},
      {label:'Load model and initialize training',state:admitted?state:'pending',detail:admitted&&!current?'Waiting for worker observations':undefined},
      {label:'Start first epoch',state:'pending'},
    ]}/>
    <p className="text-xs text-gray-400">Live epoch progress appears when the worker reports training activity.</p>
  </section>
}
