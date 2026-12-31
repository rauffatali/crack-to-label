import {useState} from 'react'
import {Link} from 'react-router-dom'
import type {LakeInventory,LakeVersion,LakeDetails} from '../api/client'
import {TrainerRefreshButton} from '../components/trainer/TrainerPresentation'

type Operation=(path:string,values:object)=>Promise<void>
const short=(id:string)=>id.slice(0,12)
const readable=(value:string)=>value.replace(/_/g,' ')
export function versionName(version:LakeVersion|undefined){
  return version?(version.name||`${version.family.toUpperCase()}${version.scale} · ${version.role}`):''
}
function named(state:LakeInventory,id:string|null|undefined){
  return id?versionName(state.versions.find(version=>version.id===id))||short(id):''
}
function loadedLabel(state:LakeInventory){
  const {runtime}=state
  const version=state.versions.find(item=>item.id===runtime.version_id)
  const name=runtime.loaded_model?.display_name||named(state,runtime.version_id)||runtime.loaded_model?.model
  const device=runtime.loaded_model?.device??runtime.device
  if(!name)return 'No model loaded'
  return [name,runtime.loaded_model?.source_label,version?.role??runtime.loaded_model?.role,runtime.preview?'preview':!runtime.version_id?'external model':null,device?.toUpperCase()].filter(Boolean).join(' · ')
}
function RuntimeStatus({state}:{state:LakeInventory}){
  const {runtime}=state
  const requested=runtime.requested_model?.display_name||named(state,runtime.requested_version)||runtime.requested_model?.model
  return <>
    {runtime.loading&&<p role="status" className="text-sm text-sky-300">Loading {requested||'model'}{runtime.requested_model?.model&&runtime.requested_model.model!==requested?` · ${runtime.requested_model.model}`:''}{runtime.requested_model?.device?` · ${runtime.requested_model.device.toUpperCase()}`:''}…</p>}
    {runtime.error&&<p role="alert" className="text-sm text-amber-200">{requested?`${requested}: `:''}{runtime.error==='annotation_insufficient_memory'?
      'Available memory is below the admission threshold. Unload the current model before trying again.':`Load failed · ${readable(runtime.error)}`}</p>}
  </>
}
export function AnnotationSummary({state,busy,openVersion,perform,refresh}:{state:LakeInventory;busy:boolean;openVersion:(id:string,purpose?:'details'|'annotation')=>void;perform:Operation;refresh:()=>void}){
  const active=state.versions.find(version=>version.id===state.active)
  const {runtime}=state
  const [preferred,setPreferred]=useState('')
  const [originalConsent,setOriginalConsent]=useState('')
  const anchor=state.operational_selection?.kind==='intake'?state.intake?.find(row=>row.id===state.operational_selection?.id):undefined
  const anchorConsentKey=anchor?state.revision+':'+anchor.sha256:''
  const choices=state.versions.filter(version=>version.status!=='rejected'&&!version.compatibility_error)
  const chosen=choices.find(version=>version.id===preferred)??choices.find(version=>version.id===runtime.version_id)??choices[0]
  return <section className="panel min-w-0 p-4" aria-label="Annotation model">
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0 flex-1">
        <h2 className="text-sm font-semibold text-gray-100">Annotation model</h2>
        <dl className="mt-2 grid gap-3 sm:grid-cols-2">
          <div className="min-w-0"><dt className="text-xs text-gray-400">Active selection</dt><dd className="mt-1 break-words font-medium">{anchor?(anchor.name||short(anchor.id))+' (original rollback anchor)':versionName(active)||named(state,state.active)||'Not selected'}</dd>{active&&<p className="mt-0.5 text-xs text-gray-400">{active.role} checkpoint</p>}</div>
          <div className="min-w-0"><dt className="text-xs text-gray-400">Currently loaded</dt><dd className="mt-1 break-words text-sm text-gray-200">{loadedLabel(state)}</dd></div>
        </dl>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {active&&<button type="button" className="btn-secondary min-h-10 text-sm" disabled={busy||runtime.loading||!!active.compatibility_error}
          onClick={()=>openVersion(active.id,'annotation')}>{runtime.preview?'Restore active model':'Load active model'}</button>}
        <button type="button" className="btn-ghost min-h-10 text-sm" disabled={busy||(!runtime.loading&&!runtime.version_id)||Boolean(runtime.loaded_model?.project_scope&&runtime.loaded_model.project_scope!==state.scope)}
          onClick={()=>void perform('/unload',{})}>Unload</button>
        <TrainerRefreshButton disabled={busy} onRefresh={refresh}/>
      </div>
    </div>
    {state.operational_selection?.evaluation_settings&&<p className="mt-2 text-xs text-gray-400">Reserved annotation configuration: {state.operational_selection.evaluation_settings.image_size} px, confidence {state.operational_selection.evaluation_settings.confidence_ppm/1e6}, IoU {state.operational_selection.evaluation_settings.iou_ppm/1e6}, maximum {state.operational_selection.evaluation_settings.max_detections} detections, CPU FP32, fixed-square letterboxing and single-label NMS. Preview is exploratory.</p>}
    {anchor&&<div className="mt-3 space-y-2 border-t border-gray-700 pt-3 text-sm">
      <label className="flex items-start gap-2"><input type="checkbox" disabled={busy||runtime.loading} checked={originalConsent===anchorConsentKey} onChange={event=>setOriginalConsent(event.target.checked?anchorConsentKey:'')}/>I trust this exact original tensor checkpoint. Load the restored original on CPU.</label>
      <button className="btn-primary" disabled={busy||runtime.loading||originalConsent!==anchorConsentKey} onClick={()=>{setOriginalConsent('');void perform('/load',{device:'cpu',trust_acknowledged:true})}}>Load restored original</button>
    </div>}
    {!active&&!anchor&&<div className="mt-3 border-t border-gray-700 pt-3">
      <p className="text-xs text-gray-400">Registration does not load or activate a model. Choose a registered checkpoint to use it for annotation.</p>
      {choices.length>0?<div className="mt-2 flex flex-wrap items-end gap-2">
        <label className="min-w-0 max-w-full text-xs text-gray-400">Registered checkpoint
          <select className="input mt-1 block max-w-full" value={chosen?.id??''} disabled={busy||runtime.loading} onChange={event=>setPreferred(event.target.value)}>
            {choices.map(version=><option key={version.id} value={version.id}>{version.name||`${version.family.toUpperCase()}${version.scale}`} · {version.role}</option>)}
          </select>
        </label>
        <button type="button" className="btn-primary min-h-8 text-xs" disabled={busy||runtime.loading||!chosen}
          onClick={()=>chosen&&openVersion(chosen.id,'annotation')}>Use for annotation</button>
      </div>:<p className="mt-1 text-xs text-gray-400">No compatible registered checkpoints are available.</p>}
    </div>}
    {runtime.version_id&&runtime.version_id!==(anchor?.id??state.active)&&<p className="mt-2 text-xs text-gray-400">The loaded model differs from the persistent active selection.</p>}
    <div className="mt-2 space-y-1"><RuntimeStatus state={state}/></div>
  </section>
}

export function AnnotationControls({state,version,detail,busy,perform}:{state:LakeInventory;version:LakeVersion;detail:LakeDetails;busy:boolean;perform:Operation}){
  const {runtime}=state
  const [device,setDevice]=useState<'cpu'|'cuda'>('cpu')
  const [consent,setConsent]=useState('')
  const [reason,setReason]=useState('')
  const active=state.active===version.id
  const reservation=active&&state.operational_selection?.id===version.id?state.operational_selection:undefined
  const effectiveDevice=reservation?'cpu':device
  const preview=version.status==='candidate'
  const baseline=state.baseline?.version_id===version.id
  const selectable=!active&&version.status!=='rejected'&&(baseline||version.status==='superseded')
  const verified=detail.verification==='verified'
  const allowed=verified&&!version.compatibility_error&&version.status!=='rejected'
  // Trust is tied to the exact registry revision, checkpoint and requested device.
  const consentKey=`${state.revision}:${version.id}:${version.sha256}:${effectiveDevice}:${active?'load':'preview'}`
  const loading=busy||runtime.loading
  function load(){
    if(!allowed||loading||consent!==consentKey||(!active&&!preview))return
    setConsent('')
    void perform(active?'/load':`/versions/${version.id}/preview`,{device:effectiveDevice,trust_acknowledged:true})
  }
  return <section aria-label="Annotation controls" className="mt-3 space-y-3">
    <p className="text-sm text-gray-300">Currently loaded: {loadedLabel(state)}</p>
    <RuntimeStatus state={state}/>
    {runtime.loaded_model?.generation&&<details className="text-xs text-gray-400"><summary className="cursor-pointer">Loaded runner identity</summary>
      <p className="mt-1 break-all">{runtime.loaded_model.model} · generation {runtime.loaded_model.generation}</p></details>}
    {!allowed?<p className="text-sm text-amber-200">{!verified?'Checkpoint verification is required.':version.compatibility_error?readable(version.compatibility_error):'Rejected models cannot be used for annotation.'}</p>:
      <>
        <Link className="btn-secondary inline-flex min-h-10" to="/annotate" state={{annotationModel:state.scope+':'+version.id}}>Open in Annotator</Link>
        {active?<p className="text-sm text-gray-400">This is the persistent active selection. Loading it is a separate, explicit action.</p>:
          preview?<p className="text-sm text-gray-400">Preview does not change the active selection or scientific baseline. To make a candidate active, use verified evaluation evidence and the scientific lifecycle controls.</p>:
          <p className="text-sm text-gray-400">Open in Annotator for session use, or change the persistent selection here.</p>}
        {selectable&&<div className="space-y-2 border-b border-gray-700 pb-3">
          <label className="block text-xs text-gray-400">Selection reason<input className="input mt-1 w-full" maxLength={500} value={reason} onChange={event=>setReason(event.target.value)}/></label>
          <button type="button" className="btn-primary min-h-10" disabled={loading||!reason.trim()} onClick={()=>{
            if(window.confirm('Change the persistent active selection? This does not load the model.')){
              setConsent('');void perform(`/versions/${version.id}/select`,{reason})
            }
          }}>Select for annotation</button>
        </div>}
        {(active||preview)&&<div className="space-y-2">
          {reservation?.evaluation_settings&&<p className="text-sm text-gray-400">Operational CPU FP32: {reservation.evaluation_settings.image_size} px, confidence {reservation.evaluation_settings.confidence_ppm/1e6}, IoU {reservation.evaluation_settings.iou_ppm/1e6}, maximum {reservation.evaluation_settings.max_detections} detections, fixed-square letterboxing and single-label NMS. Prediction settings are locked to this reservation.</p>}
          <label className="block text-xs text-gray-400">Inference device<select className="input mt-1 block w-full" value={effectiveDevice}
            disabled={loading||!!reservation} onChange={event=>{setConsent('');setDevice(event.target.value as typeof device)}}>
            <option value="cpu">CPU</option><option value="cuda">CUDA</option>
          </select></label>
          <label className="flex items-start gap-2 text-sm text-gray-300"><input className="mt-1" type="checkbox" checked={consent===consentKey}
            disabled={loading} onChange={event=>setConsent(event.target.checked?consentKey:'')}/>
            <span>I trust the Trainer checkpoint being loaded. PyTorch checkpoints can execute serialized code.</span></label>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-primary min-h-10" disabled={loading||consent!==consentKey} onClick={load}>
              {active?(runtime.preview?'Restore active model':'Load active model'):'Preview model'}
            </button>
            {runtime.version_id===version.id&&!runtime.loading&&<Link className="btn-secondary min-h-10" to="/annotate">Open Annotator</Link>}
          </div>
        </div>}
      </>}
  </section>
}
