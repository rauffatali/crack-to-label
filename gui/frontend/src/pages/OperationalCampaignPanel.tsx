import {useEffect,useState} from 'react'
import {api,modelLakeError,type LakeInventory,type TrainerAuthority,type PartitionSummary,type TrainerSubmission,type TrainerEvaluationConfig,type OperationalPreconditions} from '../api/client'

import {EvaluationNumericFields} from '../components/trainer/EvaluationSettingsFields'
import {validEvaluationSettings} from '../api/trainerPending'

const short=(id:string)=>id.slice(0,12)
const defaults:TrainerEvaluationConfig={image_size:320,batch_size:2,confidence_ppm:1000,iou_ppm:450000,seed:19,precision:'fp32',max_detections:32,inference_profile:'square_letterbox_v1'}
const fields=[['min_images','Minimum test images',95],['min_groups','Minimum independent test groups',95],['min_instances_per_class','Minimum test instances per class',1000000],['min_ap_ppm','Minimum mAP50-95 per class and overall (ppm)',1000000]] as const

export function OperationalCampaignPanel({state,authority,disabled,perform}:{state:LakeInventory;authority:TrainerAuthority;disabled:boolean;perform:(path:string,values:object)=>Promise<void>}){
  const [opened,setOpened]=useState(false)
  const [settings,setSettings]=useState<TrainerEvaluationConfig>(defaults)
  const [preflight,setPreflight]=useState<OperationalPreconditions>()
  const [partitions,setPartitions]=useState<PartitionSummary[]>([])
  const [preparations,setPreparations]=useState<TrainerSubmission[]>([])
  const [error,setError]=useState('')
  const [intake,setIntake]=useState('')
  const [partition,setPartition]=useState('')
  const [preparation,setPreparation]=useState('')
  const [criteria,setCriteria]=useState<Record<string,string>>({})
  const [delta,setDelta]=useState('')
  const [reason,setReason]=useState('')
  const [reviewed,setReviewed]=useState(false)
  const [independent,setIndependent]=useState(false)
  const campaign=state.operational_campaigns?.[0]
  const selection=state.operational_selection
  const allowedIntakes=(state.intake??[]).filter(row=>row.tensor_training)
  useEffect(()=>{
    if(!opened)return
    const controller=new AbortController()
    setPreflight(undefined)
    api.getOperationalPreconditions(authority,controller.signal).then(result=>{
      if(!controller.signal.aborted)setPreflight(result)
    }).catch(issue=>{if(!controller.signal.aborted)setError(modelLakeError(issue))})
    if(campaign)return()=>controller.abort()
    Promise.all([api.getTrainerPartitions(authority,controller.signal),api.getTrainerSubmissions(authority,controller.signal,null)]).then(([p,s])=>{
      if(controller.signal.aborted)return
      if(p.project_scope!==authority.project_scope||s.project_scope!==authority.project_scope)throw new Error('Project changed')
      setPartitions(p.items);setPreparations(s.items.filter(row=>row.status==='preparation_ready'&&row.kind==='training'))
    }).catch(issue=>{if(!controller.signal.aborted)setError(modelLakeError(issue))})
    return()=>controller.abort()
  },[opened,campaign,authority.project_scope,authority.control_token,state.revision])
  const coverageValid=fields.every(([key,,max])=>Number.isSafeInteger(Number(criteria[key]))&&Number(criteria[key])>=1&&Number(criteria[key])<=max)
  const canDeclare=!!state.policy&&!!intake&&!!partition&&!!preparation&&coverageValid&&reviewed&&independent&&!!reason.trim()&&!state.active&&validEvaluationSettings(settings)&&preflight?.can_declare===true&&preflight.revision===state.revision&&preflight.ready_preparation_id===preparation
  if(!campaign&&!allowedIntakes.length)return null
  return <details className="panel min-w-0 p-4 space-y-3" onToggle={event=>setOpened(event.currentTarget.open)}>
    <summary className="cursor-pointer font-semibold">Operational adoption and rollback</summary>
    <p className="text-sm text-gray-400">First closed adaptation cycle only. Reserve reviewed target evidence before the original evaluation or training starts. Original-domain retention remains unknown; this is not scientific promotion.</p>
    <p className="text-sm text-gray-400">One ready preparation, one original evaluation, one adaptation and one candidate evaluation only. Extra or failed submissions can invalidate the reservation. An existing history is not erased to establish eligibility.</p>
    {opened&&<div className="text-sm" aria-live="polite">
      {preflight?<><p>Campaign stage: {preflight.phase.replace(/_/g,' ')} ({preflight.run_count} runs, {preflight.receipt_count} submissions)</p>{preflight.reasons.map(reason=><p key={reason} className="text-amber-200">{reason}</p>)}</>:<p>{error||'Checking campaign preconditions...'}</p>}
      <button type="button" className="btn-secondary" disabled={disabled} onClick={()=>api.getOperationalPreconditions(authority).then(setPreflight).catch(issue=>{setPreflight(undefined);setError(modelLakeError(issue))})}>Refresh preconditions</button>
    </div>}
    {campaign?<div className="space-y-2 text-sm">
      <p>Reserved campaign: {short(campaign.id)}{campaign.status?` (${campaign.status})`:''}</p>
      {campaign.closure&&<p role="status" className="text-amber-200 break-words">Campaign closed: {campaign.closure.reason}. Its evidence is kept, but it cannot be adopted, reopened or declared again. Ordinary evaluations are available.</p>}
      <p>Original: {state.intake?.find(row=>row.id===campaign.anchor.id)?.name||short(campaign.anchor.id)}</p>
      <p>Target snapshot: {campaign.test_snapshot_id}</p>
      <p>Use this exact target and evaluation configuration for both original and child: {JSON.stringify(campaign.settings)}</p>
      {campaign.status!=='closed'&&<p>Retain the original evaluation, train the prepared model, register the result, and retain its target evaluation. Open the candidate's imported-parent assessment to decide adoption.</p>}
      <p>Operational selection: {selection?short(selection.id)+(selection.kind==='intake'?' (original)':' (adapted)'):'Not adopted'}</p>
      {selection?.kind==='registered'&&<div className="space-y-2">
        <label>Rollback reason<input className="input w-full" maxLength={500} value={reason} onChange={event=>setReason(event.target.value)} disabled={disabled}/></label>
        <button type="button" className="btn-secondary" disabled={disabled||!reason.trim()} onClick={()=>{if(window.confirm('Restore the original annotation selection? Loading it remains a separate action.'))void perform('/operational/rollback',{reason})}}>Restore original</button>
      </div>}
      {campaign.status==='active'&&<div className="space-y-2">
        <p>While this campaign is active, only its reserved evaluations are accepted. If it failed, did not pass its assessment, or its candidate was rejected, close it to resume ordinary evaluations in this project.</p>
        <label>Closure reason<input className="input w-full" maxLength={500} value={reason} onChange={event=>setReason(event.target.value)} disabled={disabled}/></label>
        <button type="button" className="btn-secondary" disabled={disabled||!reason.trim()} onClick={()=>{if(window.confirm('Close this campaign permanently? Its candidate can never be adopted through it, and this project cannot reserve another campaign.'))void perform('/operational/close',{campaign_id:campaign.id,reason})}}>Close campaign</button>
      </div>}
    </div>:<div className="space-y-3 text-sm">
      {!state.policy&&<div className="space-y-2">
        <p>Save the comparison policy before reserving the target population.</p>
        <label>Required minimum mAP50-95 change (-1 to 1)<input type="number" step="any" min={-1} max={1} className="input w-full" value={delta} onChange={event=>setDelta(event.target.value)} disabled={disabled}/></label>
        <button type="button" className="btn-secondary" disabled={disabled||!delta.trim()||!Number.isFinite(Number(delta))||Math.abs(Number(delta))>1}
          onClick={()=>{if(window.confirm('Save this prospective comparison policy?'))void perform('/policy',{rules:[{metric:'box.map50_95',direction:'maximize',minimum:Number(delta),required:true}]})}}>Save predeclared policy</button>
      </div>}
      {state.policy&&<div><p>Predeclared policy: {short(state.policy.id)}</p>{state.policy.rules.map((rule,index)=><p key={index}>{rule.metric}: {rule.direction}, minimum change {rule.minimum}{rule.required?' (required)':''}</p>)}</div>}
      {error&&<p role="alert" className="text-red-300">{error}</p>}
      <label>Original tensor checkpoint<select className="input w-full" value={intake} onChange={event=>setIntake(event.target.value)} disabled={disabled}><option value="">Select original</option>{allowedIntakes.map(row=><option key={row.id} value={row.id}>{row.name||short(row.id)}</option>)}</select></label>
      <label>Frozen reviewed partition<select className="input w-full" value={partition} onChange={event=>setPartition(event.target.value)} disabled={disabled}><option value="">Select partition</option>{partitions.map(row=><option key={row.partition_id} value={row.partition_id}>{short(row.partition_id)} - {row.counts.test} test images</option>)}</select></label>
      <label>Ready preparation<select className="input w-full" value={preparation} onChange={event=>setPreparation(event.target.value)} disabled={disabled}><option value="">Select preparation</option>{preparations.map(row=><option key={row.submission_id} value={row.submission_id}>{row.experiment_name||short(row.submission_id)}</option>)}</select></label>
      <div className="grid gap-2 sm:grid-cols-2">{fields.map(([key,label,max])=><label key={key}>{label}<input className="input w-full" type="number" min={1} max={max} step={1} value={criteria[key]??''} onChange={event=>setCriteria(old=>({...old,[key]:event.target.value}))} disabled={disabled}/></label>)}</div>
      <p className="text-xs text-gray-400">1,000,000 ppm = 100%. Choose adequacy limits before any target evaluation.</p>
      <fieldset className="grid gap-2 sm:grid-cols-2"><legend>Reserved evaluation and annotation settings</legend>
        <EvaluationNumericFields settings={settings} onChange={setSettings} disabled={disabled}/>
      </fieldset>
      <p className="text-xs text-gray-400">CPU FP32, 96-320 px in multiples of 32. Fixed square letterboxing and single-label NMS bind the reserved evaluation and annotation input size, confidence, IoU and maximum detections; batch and seed belong to evaluation. Exploratory inference and downstream geometry editing are not qualified by this decision.</p>
      <label className="flex items-start gap-2"><input type="checkbox" checked={reviewed} disabled={disabled} onChange={event=>setReviewed(event.target.checked)}/>I attest that all target classes and annotations have been fully reviewed.</label>
      <label className="flex items-start gap-2"><input type="checkbox" checked={independent} disabled={disabled} onChange={event=>setIndependent(event.target.checked)}/>I attest target acquisition independence, including grouping related images. This is not independently proven by the software.</label>
      <label>Reason<input className="input w-full" maxLength={500} value={reason} onChange={event=>setReason(event.target.value)} disabled={disabled}/></label>
      <button type="button" className="btn-primary" disabled={disabled||!canDeclare} onClick={()=>{if(window.confirm('Reserve this first-cycle target and policy before any execution?'))void perform('/operational/campaigns',{intake_id:intake,partition_id:partition,preparation_id:preparation,criteria:Object.fromEntries(fields.map(([key])=>[key,Number(criteria[key])])),settings,reviewed,independence_attested:independent,reason})}}>Reserve operational campaign</button>
    </div>}
  </details>
}
