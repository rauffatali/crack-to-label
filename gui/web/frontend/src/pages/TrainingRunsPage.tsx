import { useEffect, useState, useRef } from 'react'
import { Link, useLocation, useSearchParams } from 'react-router-dom'
import AnnotatorLink from '../components/AnnotatorLink'
import { api } from '../api/client'
import { useStore } from '../store'
import TrainingStartForm from './TrainingStartForm'
import TrainerResumeSetup from './TrainerResumeSetup'
import TrainerRunResults from './TrainerRunResults'
import TrainerExperimentHistory from './TrainerExperimentHistory'
import { TrainerStoragePanel } from './TrainerStoragePanel'
import { ProjectLake } from './ModelLakePage'
import { IcoPlus, IcoSettings } from '../components/icons/Icons'

export default function TrainingRunsPage() {
  const datasetPath = useStore((store) => store.datasetPath)
  const [query] = useSearchParams()
  const main = useRef<HTMLElement>(null)
  const view = query.get('view')
  const resultId = view === 'results' ? query.get('run') : null
  useEffect(() => { main.current?.scrollTo({top:0}) }, [view,resultId])
  return (
    <main ref={main} className={`h-[100dvh] overflow-y-auto overflow-x-hidden bg-gray-900 text-gray-200 px-4 ${query.get('view') === 'new' ? 'scroll-pt-36 scroll-pb-28' : ''}`}>
      <div className="max-w-[1400px] mx-auto space-y-5 pt-6 pb-12">
        <nav className="flex flex-wrap items-center gap-3" aria-label="Primary pages">
          <AnnotatorLink />
          <Link to="/collector" className="btn-ghost text-sm text-gray-400 py-1.5 px-2">Collector</Link>
          <Link to="/analytics" className="btn-ghost text-sm text-gray-400 py-1.5 px-2">Analytics</Link>
          <Link to={query.has('cycle') ? '/human-loop?' + new URLSearchParams({cycle: query.get('cycle')!}) : '/human-loop'}
            className="btn-ghost text-sm text-gray-400 py-1.5 px-2">Human Loop</Link>
          <Link to="/setup" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Setup</Link>
        </nav>
        <header>
          <h1 className="text-3xl font-semibold text-gray-100">Trainer</h1>
          <p className="mt-1 text-sm text-gray-400">Your models first. Technical training details stay one click away.</p>
        </header>
        {datasetPath ? <ProjectTraining key={datasetPath} /> : <p>Open a project to view its training history.</p>}
      </div>
    </main>
  )
}

const advancedPages = [
  ['storage','Manage storage','Inspect retained resources and preview safe cleanup.'],
  ['compute','Compute information','Review available execution profiles and devices.'],
  ['lifecycle','Model lifecycle settings','Configure baseline, evaluation policy and promotion.'],
] as const

function TrainerAdvancedMenu({view}:{view:string}){
  const [open,setOpen]=useState(false)
  const button=useRef<HTMLButtonElement>(null)
  const location=useLocation()
  useEffect(()=>setOpen(false),[location.key])
  return <div className="sm:relative" onBlur={event=>{
    if(!event.currentTarget.contains(event.relatedTarget as Node|null))setOpen(false)
  }} onKeyDown={event=>{
    if(event.key==='Escape'){event.preventDefault();setOpen(false);button.current?.focus()}
  }}>
    <button ref={button} type="button" className={`btn-secondary min-h-11 ${advancedPages.some(([id])=>id===view)?'border-blue-400 text-blue-200':''}`}
      aria-expanded={open} aria-controls="trainer-advanced-links" onClick={()=>setOpen(value=>!value)}>
      <IcoSettings/> Advanced <span aria-hidden="true" className="text-gray-400">{open?'▴':'▾'}</span>
    </button>
    {open&&<div id="trainer-advanced-links" className="absolute left-0 right-0 top-full z-30 mt-2 space-y-1 rounded-lg border border-gray-700 bg-gray-800 p-2 shadow-xl sm:left-auto sm:w-72">
      {advancedPages.map(([id,label,description])=><Link key={id} className="block rounded-md p-3 hover:bg-gray-700 focus-visible:ring-2 focus-visible:ring-blue-400"
        to={`/trainer?view=${id}`} aria-label={label} aria-current={view===id?'page':undefined} onClick={()=>setOpen(false)}>
        <span className="block text-sm font-medium">{label}</span><span className="mt-1 block text-xs text-gray-400">{description}</span>
      </Link>)}
    </div>}
  </div>
}

function ProjectTraining() {
  const [query, setQuery] = useSearchParams()
  const location = useLocation()
  // In-place wizard transitions retain their instance; external navigation restores a new one.
  const wizardKey = typeof location.state?.trainerWizardKey === 'string'
    ? location.state.trainerWizardKey : location.key
  const run = query.get('run')
  const view = query.get('view') ?? (run ? 'runs' : 'models')
  const cycle = query.get('cycle')
  const resultQuery = (view: string, id: string) => ({view, run: id, ...(cycle ? {cycle} : {})})
  const follow = (id: string) => setQuery(resultQuery('runs', id))
  return <>
    <div className="relative flex flex-wrap items-center gap-3 border-b border-gray-700 pb-3">
      {view === 'results' ? <nav aria-label="Trainer workspace" className="flex flex-wrap items-center gap-2 text-sm">
        <Link to="/trainer?view=runs" className="btn-ghost min-h-11">Training runs</Link>
        <span aria-hidden="true" className="text-gray-500">/</span>
        <span aria-current="page" className="font-medium text-gray-100">Results</span>
        <Link to="/trainer" className="btn-ghost min-h-11">Models</Link>
      </nav> : view === 'new' ? <nav aria-label="Trainer workspace" className="flex flex-wrap items-center gap-2 text-sm">
        <Link to="/trainer" className="btn-ghost min-h-11">Models</Link>
        <span aria-hidden="true" className="text-gray-500">/</span>
        <span aria-current="page" className="font-medium text-gray-100">{query.has('resume')?'Resume training':'New training'}</span>
      </nav> : <nav aria-label="Trainer workspace" className="flex flex-wrap gap-1 rounded-lg border border-gray-700 bg-gray-800 p-1">
        {([['models', 'Models'], ['runs', 'Training runs']]).map(([id, label]) =>
          <Link key={id} to={id === 'models' ? '/trainer' : `/trainer?view=${id}`}
            aria-current={view === id ? 'page' : undefined}
            className={['rounded-md px-3 py-2 text-sm font-medium outline-none',
              'focus-visible:ring-2 focus-visible:ring-blue-400 focus-visible:ring-offset-2 focus-visible:ring-offset-gray-900',
              view === id ? 'bg-blue-600 text-white' : 'text-gray-300 hover:bg-gray-700 hover:text-white'].join(' ')}>{label}</Link>)}
      </nav>}
      {view !== 'new' && view !== 'results' && <TrainerAdvancedMenu view={view}/>}
      {view !== 'new' && view !== 'results' && <Link to="/trainer?view=new" className="btn-primary min-h-11 px-4 sm:ml-auto">
        <IcoPlus />
        Start new training
      </Link>}
      {view === 'new' && <Link to="/trainer?view=runs" className="btn-ghost min-h-11 sm:ml-auto">Training runs</Link>}
    </div>
    {view === 'models' && <ProjectLake key={query.toString()} />}
    {view === 'runs' && <TrainerExperimentHistory key={run ?? ''} submittedRun={run} follow={follow} />}
    {view === 'results' && <TrainerRunResults key={run ?? ''} id={run} follow={follow} />}
    {view === 'storage' && <TrainerStoragePanel />}
    {view === 'compute' && <TrainerCompute />}
    {view === 'lifecycle' && <ProjectLake key={query.toString()} lifecycleOnly/>}
    {view === 'new' && (query.has('resume')&&!query.has('submission')?<TrainerResumeSetup key={query.get('resume')!} runId={query.get('resume')!}/>:<TrainingStartForm key={wizardKey} wizardKey={wizardKey} onRun={follow}
      onResults={id=>setQuery(resultQuery('results', id))} />)}
  </>
}

function TrainerCompute() {
  const [cap, setCap] = useState<Awaited<ReturnType<typeof api.getTrainerCapabilities>> | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let active = true
    void api.getTrainerCapabilities().then(value => { if (active) setCap(value) })
      .catch(() => { if (active) setFailed(true) })
    return () => { active = false }
  }, [])
  if (!cap) return <p role="status">{failed ? 'Compute capabilities are unavailable.' : 'Checking compute capabilities…'}</p>
  return <section className="panel p-4"><h2 className="text-lg font-semibold text-gray-100">Compute information</h2>
    <p>{cap.framework_available ? 'Trainer framework available' : 'Trainer framework unavailable'}</p>
    <ul className="mt-3 space-y-2">{Object.entries(cap.profiles).map(([profile, devices]) =>
      <li key={profile}>{profile === 'trusted-local-v1' ? 'Local' : profile === 'strict-linux-cpu-v1' ? 'Local (isolated Linux CPU)' : profile} · {
        devices.map(id => cap.devices.find(device => device.id === id)?.label ?? id).join(', ') || 'Unavailable'}</li>)}</ul>
  </section>
}
