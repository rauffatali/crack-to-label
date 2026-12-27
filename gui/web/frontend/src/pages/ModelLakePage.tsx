import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useLocation, useSearchParams } from 'react-router-dom'
import AnnotatorLink from '../components/AnnotatorLink'
import axios from 'axios'
import { api, modelLakeError, type LakeDetails, type LakeInventory, type LakeRule,
  type LakeVersion, type LakeMetric, type TrainerCapabilities, type TrainerContext, type TrainerAuthority, type TrainerSubmission, type TrainerEvaluationConfig } from '../api/client'
import {bindTrainerCache,peekTrainerDisplay,readTrainerDisplay,forgetTrainerCache} from '../api/trainerReadCache'
import { useStore } from '../store'
import {labelDevice,labelProfile} from '../components/trainer/computeLabels'
import HeldOutSnapshotPicker from '../components/trainer/HeldOutSnapshotPicker'
import ShapeProfileFields, { defaultShapeProfile } from '../components/trainer/ShapeProfileFields'
import { MaskShapeResults } from './TrainerEvaluationEvidence'
import {describe} from './TrainerSubmissionHistory'
import TrainerModelLibrary, { type RegisteredTestSeed } from './TrainerModelLibrary'
import { defaultEvaluationSettings, EvaluationNumericFields, EvaluationGeometryIssues } from '../components/trainer/EvaluationSettingsFields'
import ModelDetailsDrawer from './ModelDetailsDrawer'
import {evaluationDraftKey,readEvaluationDraft,readEvaluationReceipt,writeDraft,clearDraft} from '../components/trainer/evaluationDraft'
import {pendingTrainerOperations,validEvaluationSettings} from '../api/trainerPending'
import type {EvaluationGeometryIssue, LakeImportedAssessment,LakeOperationalCampaign,LakeOperationalAssessment} from '../api/client'
import {OperationalCampaignPanel} from './OperationalCampaignPanel'
import {AnnotationSummary,AnnotationControls,versionName} from './TrainerAnnotationControls'

const field = 'input w-full rounded border border-gray-600 bg-gray-900 p-2 text-sm'
const panel = 'panel min-w-0 space-y-3 p-4'
const hex64 = /^[0-9a-f]{64}$/
const runId = /^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/
const newRule: LakeRule = { metric: 'box.map50_95', direction: 'maximize', minimum: 0, required: true }
const bytes = (value: number) => value.toLocaleString()
const short = (value: string | null) => value?.slice(0, 12) ?? 'None'
const format = (value: string) => value.replace(/_/g, ' ')

type Operation = (path: string, values: object) => Promise<void>

function PolicyEditor({ rules, metrics, disabled, submit }: {
  rules: LakeRule[]; metrics: LakeMetric[]; disabled: boolean; submit: Operation;
}) {
  const choices = metrics.filter(metric => metric.policy_eligible)
  const [draft, setDraft] = useState(rules.length ? rules : [newRule])
  function update(index: number, patch: Partial<LakeRule>) {
    setDraft(current => current.map((rule, row) => row === index ? { ...rule, ...patch } : rule))
  }
  return <form className={panel} onSubmit={event => {
    event.preventDefault()
    if (window.confirm('Save these promotion rules? Existing assessments will expire.')) void submit('/policy', { rules: draft })
  }}>
    <h2 className="font-semibold">Promotion policy</h2>
    <p className="text-sm text-gray-300">A minimum below zero permits a measured decrease. Required metrics must be available in both evaluations.</p>
    {draft.map((rule, index) => <fieldset key={index} className="grid gap-2 rounded border border-gray-700 p-3 sm:grid-cols-3">
      <legend className="text-sm">Rule {index + 1}</legend>
      <label>Metric <select aria-label="Metric" className={field} value={rule.metric} required
        onChange={event => {
          const selected = choices.find(metric => metric.id === event.target.value)
          if (selected) update(index, { metric: selected.id, direction: selected.direction ?? 'maximize' })
        }}>
        <option value="" disabled>Choose a metric</option>
        {rule.metric && !choices.some(metric => metric.id === rule.metric) &&
          <option value={rule.metric}>{rule.metric} · unavailable for selected model</option>}
        {choices.map(metric => <option key={metric.id} value={metric.id}>
          {metric.label}{metric.availability === 'unavailable' ? ' · currently unavailable' : ''}
        </option>)}
      </select></label>
      <label>Direction <select className={field} value={rule.direction}
        onChange={event => update(index, { direction: event.target.value as LakeRule['direction'] })}>
        <option value="maximize">Maximize</option><option value="minimize">Minimize</option>
      </select></label>
      <label>Minimum improvement <input className={field} type="number" step="any" min={-1} max={1} required
        value={Number.isNaN(rule.minimum) ? '' : rule.minimum}
        onChange={event => update(index, { minimum: event.target.valueAsNumber })} /></label>
      <label><input type="checkbox" checked={rule.required}
        onChange={event => update(index, { required: event.target.checked })} /> Required</label>
      <button type="button" className="btn-secondary" disabled={draft.length === 1}
        onClick={() => setDraft(current => current.filter((_, row) => row !== index))}>Remove rule</button>
    </fieldset>)}
    <div className="flex flex-wrap gap-2">
      <button type="button" className="btn-secondary" disabled={draft.length >= 32}
        onClick={() => setDraft(current => [...current, { ...newRule, metric: '' }])}>Add rule</button>
      <button className="btn-primary" disabled={disabled || !draft.some(rule => rule.required)
        || draft.some(rule => !choices.some(metric => metric.id === rule.metric))
        || new Set(draft.map(rule => rule.metric)).size !== draft.length}>Save policy</button>
    </div>
  </form>
}

function EvaluateVersion({ capability, detail, comparison, attach, disabled, segmentation, initialTest, testSeed, onFinished }: { capability: TrainerCapabilities;
  detail: LakeDetails; comparison: LakeInventory['comparison']; attach: (id: string) => Promise<void>; disabled: boolean; segmentation: boolean;
  initialTest?: boolean; testSeed?: RegisteredTestSeed; onFinished: (id:string)=>void }) {
  const profile = detail.source.execution_profile
  const devices = capability.profiles[profile] ?? []
  const draftKey=evaluationDraftKey(capability.project_scope,detail.source.run_id,detail.source.output_sha256??detail.id,detail.id)
  const origin=JSON.stringify([initialTest,testSeed?.snapshot,testSeed?.settings])
  const [restored]=useState(()=>{
    const draft=readEvaluationDraft(draftKey)
    const sameEntry=draft&&(!initialTest||draft.dataset==='independent_test')&&!testSeed?.snapshot&&!testSeed?.settings
    return draft&&draft.role===detail.source.role&&(draft.origin===origin||sameEntry)?draft:null
  })
  const [device, setDevice] = useState(restored?.device??devices[0] ?? '')
  const [population, setPopulation] = useState<'training_validation' | 'independent_test'>(restored?.dataset??(initialTest?'independent_test':'training_validation'))
  const [snapshot, setSnapshot] = useState(restored?.snapshot??testSeed?.snapshot??'')
  const [geometryIssues,setGeometryIssues]=useState<EvaluationGeometryIssue[]>([])
  const [saved,setSaved]=useState(false)
  const live=useRef<AbortController|null>(null)
  useEffect(()=>{
    const controller=new AbortController();live.current=controller
    return()=>controller.abort()
  },[])
  const [snapshotBusy, setSnapshotBusy] = useState(false)
  const [settings,setSettings]=useState<TrainerEvaluationConfig>(()=>restored?.settings??(testSeed?.settings?{...testSeed.settings}:{
    ...defaultEvaluationSettings,...(segmentation&&capability.shape_evaluation_version===1?
      {max_detections:32,shape_metrics:defaultShapeProfile(detail.source.classes)}:{}),
  }))
  const [useBaseline, setUseBaseline] = useState(false)
  const historyKey = `ctl:model-lake:evaluation:${capability.project_scope}:${detail.id}`
  const [submissionId, setSubmissionId] = useState(() => readEvaluationReceipt(draftKey)||sessionStorage.getItem(historyKey)||'')
  const [recovering, setRecovering] = useState(Boolean(submissionId))
  const [receipt, setReceipt] = useState<Pick<TrainerSubmission, 'submission_id' | 'status' | 'run_id' | 'error'> | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const validationMembers = detail.source.plan.split_plan.validation_member_ids
  const baselineMembers = new Set(comparison?.member_ids ?? [])
  const matchingValidationIds = baselineMembers.size > 0 && validationMembers.length === baselineMembers.size
    && validationMembers.every(member => baselineMembers.has(member))
  const canReuse = comparison?.dataset === 'independent_test'
    ? Boolean(comparison.selection?.snapshot_id)
    : matchingValidationIds && comparison?.source_run_id === detail.source.run_id
  const reuse = useBaseline && canReuse
  const dataset = reuse && comparison ? comparison.dataset : population
  const snapshotId = reuse && comparison ? comparison.selection?.snapshot_id ?? '' : snapshot
  const running = receipt && ['preparing', 'running', 'cancel_requested','run_associated','preparation_unverified','requires_intervention'].includes(receipt.status)
  const locked=disabled||busy||recovering||!!running
  const [statusRetry,setStatusRetry]=useState(0)
  useEffect(()=>{setGeometryIssues([])},[dataset,snapshotId])
  function persistDraft(nextSnapshot=snapshotId){
    const effective=reuse&&comparison?comparison.settings:settings
    if(validEvaluationSettings(effective))setSaved(writeDraft(draftKey,{origin:restored?.origin??origin,role:detail.source.role,
      dataset,snapshot:nextSnapshot,device,settings:effective,members:[]}))
    else setSaved(false)
  }
  useEffect(()=>{persistDraft()},[draftKey,origin,dataset,snapshotId,device,settings,reuse,comparison])
  function changeSnapshot(value:string){setSnapshot(value);persistDraft(value)}
  const attached = !!receipt?.run_id && Object.values(detail.evaluations).some(entry => entry.result.run_id === receipt.run_id)
  const notified=useRef('')
  useEffect(()=>{
    if(receipt?.status==='finished'&&receipt.run_id&&notified.current!==receipt.run_id){
      notified.current=receipt.run_id
      forgetTrainerCache(capability.project_scope)
      onFinished(receipt.run_id)
    }
  },[receipt,onFinished,capability.project_scope])

  useEffect(() => {
    if (!submissionId) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    let credentials = capability
    async function refresh() {
      try {
        let value
        try {
          value = await api.getTrainerSubmission(credentials, submissionId)
        } catch (failure) {
          if (!axios.isAxiosError(failure) || failure.response?.status !== 403) throw failure
          credentials = await api.getTrainerCapabilities()
          if (controller.signal.aborted || credentials.project_scope !== capability.project_scope) return
          value = await api.getTrainerSubmission(credentials, submissionId)
        }
        if (controller.signal.aborted) return
        if (value.submission_id!==submissionId||value.scope_id !== capability.project_scope || value.kind !== 'evaluation' ||
            value.model_version_id !== detail.id||
            (value.evaluation_source_run_id!==undefined&&value.evaluation_source_run_id!==detail.source.run_id)||
            (capability.evaluation_geometry_version===1&&value.evaluation_source_run_id!==detail.source.run_id)) {
          setRecovering(true)
          setError('This receipt cannot be verified for the selected model version.')
          return
        }
        setReceipt(value)
        setRecovering(false);setError('')
        if (value.run_id) sessionStorage.setItem(historyKey + ':run', value.run_id)
        if (['finished', 'failed', 'cancelled', 'requires_intervention', 'interrupted',
              'preparation_unverified', 'run_associated'].includes(value.status)) return
      } catch (failure) {
        if (controller.signal.aborted) return
        const savedRun = sessionStorage.getItem(historyKey + ':run')
        if (savedRun) {
          try {
            const run = await api.getTrainerRun(capability.project_scope, savedRun, controller.signal)
            if (controller.signal.aborted) return
            if (run.submission_id || run.evaluation_source_run_id !== detail.source.run_id) {
              setRecovering(false)
              setError('Evaluation receipt is unavailable. Check submission history.')
              return
            }
            const status = run.state === 'SUCCEEDED' ? 'finished' : run.state === 'CANCELLED' ? 'cancelled'
              : run.state === 'FAILED' || run.state === 'INTERRUPTED' ? 'failed'
              : run.state === 'CANCEL_REQUESTED' ? 'cancel_requested' : 'running'
            setRecovering(false)
            setReceipt({ submission_id: submissionId, status, run_id: savedRun, error: run.error?.code ?? null })
            if (['finished', 'failed', 'cancelled'].includes(status)) return
          } catch {
            if (!controller.signal.aborted) setError('Evaluation status is unavailable.')
          }
        } else {
          const pending=pendingTrainerOperations(capability.project_scope).some(item=>item.intent.submission_id===submissionId)
          if(axios.isAxiosError(failure)&&failure.response?.status===404&&!pending){
            clearDraft(draftKey?draftKey+':receipt':null);sessionStorage.removeItem(historyKey)
            setSubmissionId('');setRecovering(false)
          }else{
            setRecovering(true)
            setError('Evaluation status is unavailable. Check Training runs for recorded evaluations or retry status.')
          }
          return
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 750)
    }
    void refresh()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [capability, detail.id, detail.source.run_id, historyKey, submissionId,statusRetry])

  async function cancel() {
    if (!receipt) return
    setBusy(true)
    setError('')
    try {
      if (receipt.run_id) {
        const run = await api.getTrainerRun(capability.project_scope, receipt.run_id, new AbortController().signal)
        await api.cancelTrainerRun(capability.project_scope, run)
        setReceipt({ ...receipt, status: 'cancel_requested' })
      } else {
        setReceipt(await api.getTrainerSubmission(capability, receipt.submission_id, true))
      }
    } catch { setError('Cancellation could not be confirmed. Check the current evaluation status.') }
    finally { setBusy(false) }
  }

  return <form className="space-y-2" onSubmit={async event => {
    event.preventDefault()
    if (snapshotBusy || locked || !devices.includes(device)) return
    setBusy(true)
    setError('');setGeometryIssues([])
    const signal=live.current?.signal
    try {
      if(dataset==='independent_test'&&capability.evaluation_geometry_version===1){
        const diagnostic=await api.getEvaluationGeometry(capability,detail.source.run_id,snapshotId,signal)
        if(signal?.aborted)return
        if(diagnostic.issues.length){setGeometryIssues(diagnostic.issues);return}
      }
      const id = crypto.randomUUID().replace(/-/g, '')
      const {shape_metrics,...baseSettings}=settings
      const evaluationSettings=segmentation&&capability.shape_evaluation_version===1&&shape_metrics?
        {...baseSettings,shape_metrics}:baseSettings
      const submitted = await api.submitTrainerEvaluation(capability, { submission_id: id,
        source_run_id: detail.source.run_id, checkpoint_role: detail.source.role, model_version_id: detail.id,
        dataset, ...(dataset === 'independent_test' ? { snapshot_id: snapshotId } : {}), profile, device,
        settings:reuse&&comparison?comparison.settings:evaluationSettings },id=>{
          writeDraft(draftKey?draftKey+':receipt':null,id)
          sessionStorage.removeItem(historyKey+':run')
          sessionStorage.setItem(historyKey,id)
        })
      if(signal?.aborted)return
      setReceipt(submitted)
      setSubmissionId(submitted.submission_id)
    } catch (issue) { if(!signal?.aborted)setError(modelLakeError(issue)) }
    finally { if(!signal?.aborted)setBusy(false) }
  }}>
    <h3 className="font-semibold">Evaluate registered checkpoint</h3>
    {saved&&<p className="text-xs text-gray-400">{restored?'Evaluation draft restored · Changes saved locally.':'Evaluation draft saved locally.'}</p>}
    {testSeed?.settings&&<p className="text-xs text-blue-200">Settings initialized from the selected test group. Changes create a separate comparison group.</p>}
    {comparison && canReuse && <label className="block"><input type="checkbox" checked={reuse} disabled={locked||snapshotBusy}
      onChange={event => setUseBaseline(event.target.checked)} /> Reuse baseline membership and settings</label>}
    {comparison?.dataset === 'training_validation' && !canReuse && <p className="text-sm text-gray-300">
      {matchingValidationIds ? 'The validation IDs match across separate training runs. Their immutable inputs still require verification.'
        : 'The original validation splits have different members.'}{' '}
      Evaluate both checkpoints on the same approved independent test snapshot for a strict comparison.
    </p>}
    <div className="grid gap-2 sm:grid-cols-2">
      <label>Evaluation dataset <select className={field} aria-label="Evaluation dataset" value={dataset} disabled={reuse||locked||snapshotBusy}
        onChange={event => setPopulation(event.target.value as typeof population)}>
        <option value="training_validation">Training validation set</option>
        <option value="independent_test">Held-out test set</option>
      </select></label>
      <div>Execution profile <p title={profile}>{labelProfile(profile)}</p></div>
      <label>Evaluation device <select className={field} value={device} disabled={locked||snapshotBusy} onChange={event => setDevice(event.target.value)}>
        {!devices.length && <option value="">Execution profile unavailable</option>}
        {devices.map(value => <option key={value} value={value}>{labelDevice(value,capability.devices)}</option>)}
      </select></label>
    </div>
    {dataset === 'independent_test' && !reuse && capability.held_out_evaluation_version === 1
      ? <HeldOutSnapshotPicker scope={capability.project_scope} capability={capability} draftKey={draftKey} value={snapshot} onChange={changeSnapshot} onBusyChange={setSnapshotBusy}
          excluded={[...(detail.source.plan.split_plan.train_member_ids ?? []), ...validationMembers]} disabled={locked||snapshotBusy} />
      : dataset === 'independent_test' && <label>Approved snapshot ID
        <input className={field} value={snapshotId} disabled={reuse||locked} onChange={event => changeSnapshot(event.target.value.trim())} />
      </label>}
    {!reuse&&<div className="grid gap-2 sm:grid-cols-2">
      <EvaluationNumericFields segmentation={segmentation} settings={settings} onChange={setSettings} disabled={locked||snapshotBusy}/>
    </div>}
    {!reuse && segmentation && capability.shape_evaluation_version === 1 && <ShapeProfileFields
      labels={detail.source.classes} value={settings.shape_metrics} onChange={shape_metrics=>setSettings(old=>({...old,shape_metrics}))} disabled={locked||snapshotBusy} />}
    <button className="btn-secondary" disabled={locked || snapshotBusy || !devices.includes(device)
      || (dataset === 'independent_test' && !hex64.test(snapshotId))}>{dataset==='independent_test'?'Start test evaluation':'Start validation evaluation'}</button>
    {busy&&<p role="status" className="text-xs text-gray-400">{dataset==='independent_test'?'Checking held-out test geometry and preparing evaluation…':'Preparing validation evaluation…'}</p>}
    <EvaluationGeometryIssues issues={geometryIssues}/>
    {error && <p role="alert">{error}</p>}
    {recovering && <div><p role="status">Recovering evaluation status…</p><button type="button" className="btn-secondary text-xs" onClick={()=>setStatusRetry(value=>value+1)}>Retry saved evaluation status</button></div>}
    {receipt && <p role="status">Evaluation {format(receipt.status)}{receipt.error ? ` · ${describe(receipt.error)} (${receipt.error})` : ''}</p>}
    {running && receipt.status !== 'cancel_requested' && <button type="button" className="btn-secondary"
      disabled={busy} onClick={() => void cancel()}>Cancel evaluation</button>}
    {receipt?.run_id && <Link className="block underline" to={`/trainer?view=${receipt.status === 'finished' ? 'results' : 'runs'}&run=${receipt.run_id}`}>{receipt.status === 'finished' ? 'Open verified evaluation results' : 'Open evaluation in Training runs'}</Link>}
    {receipt?.status === 'finished' && receipt.run_id && !attached && <button type="button" className="btn-secondary"
      disabled={disabled} onClick={() => void attach(receipt.run_id!)}>Attach completed evaluation</button>}
    {attached && <p role="status">Verified evaluation attached</p>}
  </form>
}

function DeferredEvaluation(props:Omit<React.ComponentProps<typeof EvaluateVersion>,'capability'>&{authority:TrainerAuthority}){
  const [capability,setCapability]=useState<TrainerCapabilities|null>(null)
  const [error,setError]=useState(false)
  const [retry,setRetry]=useState(0)
  useEffect(()=>{
    const request=new AbortController()
    setError(false);setCapability(null)
    api.getTrainerCapabilities(undefined,request.signal).then(value=>{
      if(!request.signal.aborted&&value.project_scope===props.authority.project_scope)setCapability(value)
      else if(!request.signal.aborted)setError(true)
    }).catch(()=>{if(!request.signal.aborted)setError(true)})
    return()=>request.abort()
  },[props.authority.project_scope,retry])
  if(!capability)return <p role={error?'alert':'status'} className="text-sm text-gray-400">
    {error?'Evaluation capabilities unavailable.':'Checking evaluation compute…'} {error&&<button type="button" className="text-blue-300 underline" onClick={()=>setRetry(value=>value+1)}>Retry</button>}
  </p>
  return <EvaluateVersion {...props} capability={capability}/>
}


function ImportedAssessmentPanel({authority,revision,version,intake,name,evidence,disabled,campaign,perform}:{
  authority:TrainerAuthority; revision:number; version:string; intake:string; name:string; evidence:string; disabled:boolean
  campaign?:LakeOperationalCampaign; perform:Operation
}) {
  const [opened,setOpened]=useState(false)
  const [entries,setEntries]=useState<LakeDetails['evaluations']>()
  const [selected,setSelected]=useState('')
  const [report,setReport]=useState<LakeImportedAssessment>()
  const [operational,setOperational]=useState<LakeOperationalAssessment>()
  const [ack,setAck]=useState(false)
  const [decisionReason,setDecisionReason]=useState('')
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const pending=useRef<AbortController|null>(null)
  useEffect(()=>{
    if(!opened||disabled)return
    const request=new AbortController()
    setEntries(undefined);setError('');setReport(undefined);setOperational(undefined);setAck(false)
    api.getIntakeEvidence(authority,intake,request.signal).then(result=>{
      if(!request.signal.aborted){setEntries(result);setSelected(Object.keys(result)[0]??'')}
    }).catch(issue=>{if(!request.signal.aborted)setError(modelLakeError(issue))})
    return ()=>request.abort()
  },[opened,disabled,authority.project_scope,authority.control_token,intake,revision])
  useEffect(()=>()=>pending.current?.abort(),[])
  async function assess(){
    if(disabled||busy||pending.current||!entries?.[selected])return
    const request=new AbortController()
    pending.current=request
    setBusy(true);setError('');setReport(undefined)
    try{
      const result=await api.updateModelLake<LakeImportedAssessment>(authority,'/versions/'+version+'/imported-assessment',
        {revision,intake_id:intake,intake_evaluation_id:selected,evaluation_id:evidence},request.signal)
      if(!request.signal.aborted){
        if(result.revision!==revision||result.baseline.version_id!==intake||result.baseline.evaluation_id!==selected||
          result.candidate.version_id!==version||result.candidate.evaluation_id!==evidence)throw new Error('Assessment identity changed')
        setReport(result)
      }
    }catch(issue){if(!request.signal.aborted)setError(modelLakeError(issue))}
    finally{pending.current=null;if(!request.signal.aborted)setBusy(false)}
  }
  async function assessOperational(){
    if(!campaign||disabled||busy||pending.current||!entries?.[selected])return
    const request=new AbortController()
    pending.current=request
    setBusy(true);setError('');setOperational(undefined);setAck(false)
    try{
      const result=await api.updateModelLake<LakeOperationalAssessment>(authority,'/versions/'+version+'/operational-assessment',
        {revision,campaign_id:campaign.id,intake_evaluation_id:selected,evaluation_id:evidence},request.signal)
      if(!request.signal.aborted){
        if(result.revision!==revision||result.campaign_id!==campaign.id||result.baseline.id!==intake||
          result.baseline.evaluation_id!==selected||result.candidate.id!==version||result.candidate.evaluation_id!==evidence)
          throw new Error('Assessment identity changed')
        setOperational(result)
      }
    }catch(issue){if(!request.signal.aborted)setError(modelLakeError(issue))}
    finally{pending.current=null;if(!request.signal.aborted)setBusy(false)}
  }
  return <section aria-label="Imported parent assessment" className="space-y-3 border-t border-gray-700 pt-3 text-sm">
    <h4 className="font-semibold">Compare with imported parent</h4>
    <p>Original weights: {name||short(intake)}</p>
    <p className="text-gray-400">This assessment does not change the active checkpoint or the scientific baseline.</p>
    <button className="btn-secondary" disabled={disabled||busy} onClick={()=>setOpened(!opened)} aria-expanded={opened}>
      {opened?'Hide parent evaluation evidence':'Show parent evaluation evidence'}
    </button>
    {opened && <>
      {error&&<p role="alert" className="text-red-300">{error}</p>}
      {!entries&&!error&&<p role="status">Reading retained parent evidence...</p>}
      {entries&&Object.keys(entries).length===0&&<p>No retained parent evaluations. <Link className="underline" to={`/model-lake?intake=${intake}`}>Attach one in External weights.</Link></p>}
      {entries&&Object.keys(entries).length>0&&<>
        <label>Original evaluation<select className={field} disabled={disabled||busy} value={selected}
          onChange={event=>{setSelected(event.target.value);setReport(undefined);setOperational(undefined);setAck(false)}}>
          {Object.entries(entries).map(([key,entry])=><option key={key} value={key}>{format(entry.result.evaluation.dataset)} - {short(entry.result.run_id)}</option>)}
        </select></label>
        <button className="btn-secondary" disabled={disabled||busy||!entries[selected]} onClick={()=>void assess()}>
          {busy?'Verifying assessment...':'Assess imported parent and child'}
        </button>
        {campaign&&<button className="btn-secondary" disabled={disabled||busy||!entries[selected]} onClick={()=>void assessOperational()}>Assess reserved operational campaign</button>}
        {operational&&<div className="space-y-2 border rounded border-gray-600 p-3">
          <p className="font-semibold">{operational.eligible?'Eligible for explicit operational adoption':'Operational adoption blocked'}</p>
          <p>Technical comparison: {format(operational.comparability.classification)}. Adequacy: {format(operational.adequacy)}.</p>
          <p>Independence: {format(operational.independence)}. Upstream membership: {format(operational.upstream_membership??'unknown')}. Original-domain retention remains unknown. Statistical adequacy is not established. No scientific baseline change.</p>
          {(operational.conflicts??[]).map(conflict=><p key={conflict} role="alert" className="text-red-300">{format(conflict)}</p>)}
          <details><summary>Coverage and declared thresholds</summary><pre className="whitespace-pre-wrap break-words text-xs">{JSON.stringify(operational.coverage,null,2)}</pre></details>
          {operational.evaluation_settings&&<p>Bound annotation settings: {operational.evaluation_settings.image_size} px, confidence {operational.evaluation_settings.confidence_ppm/1e6}, IoU {operational.evaluation_settings.iou_ppm/1e6}, max detections {operational.evaluation_settings.max_detections}, CPU FP32, fixed-square letterboxing, single-label NMS.</p>}
          {operational.outcomes.map((row,index)=><p key={index}>{row.rule.metric}: {row.baseline??'Unavailable'} to {row.candidate??'Unavailable'} ({format(row.outcome)})</p>)}
          {operational.eligible&&<><label>Adoption reason<input className={field} maxLength={500} value={decisionReason} onChange={event=>setDecisionReason(event.target.value)} disabled={disabled||busy}/></label>
            <label className="flex items-start gap-2"><input type="checkbox" checked={ack} onChange={event=>setAck(event.target.checked)} disabled={disabled||busy}/>I accept unknown original-domain retention and the limits of target-only evidence.</label>
            <button type="button" className="btn-primary" disabled={disabled||busy||!ack||!decisionReason.trim()} onClick={()=>{if(window.confirm('Adopt this verified candidate for annotation? No automatic loading or scientific promotion.'))void perform('/versions/'+version+'/operational-adopt',{campaign_id:operational.campaign_id,intake_evaluation_id:selected,evaluation_id:evidence,assessment_id:operational.id,reason:decisionReason,limitations_acknowledged:true})}}>Adopt for annotation</button>
          </>}
        </div>}
      </>}
      {report&&<div className="space-y-2 rounded border border-gray-600 p-3" role="status">
        <p className="font-semibold">Operational adoption unavailable</p>
        <dl className="grid gap-2 sm:grid-cols-2">
          <div><dt>Technical comparability</dt><dd>{format(report.comparability.classification)}</dd></div>
          <div><dt>Direct training and validation exclusion</dt><dd>{format(report.local_exclusions)}</dd></div>
          <div><dt>Target independence</dt><dd>{format(report.independence)}</dd></div>
          <div><dt>Original-domain retention</dt><dd>{format(report.retention)}</dd></div>
        </dl>
        {!!report.conflicts.length&&<p>Conflicts: {report.conflicts.map(format).join(', ')}</p>}
        {!!report.missing.length&&<p>Missing evidence: {report.missing.map(format).join(', ')}</p>}
        <p>Near duplicates and full campaign history remain unverified. Metric thresholds alone do not authorize adoption.</p>
        {!!report.outcomes.length&&<div className="overflow-auto"><table className="w-full text-left">
          <thead><tr>{['Rule','Original','Child','Outcome'].map(label=><th key={label} scope="col">{label}</th>)}</tr></thead>
          <tbody>{report.outcomes.map((row,index)=><tr key={row.rule.metric+':'+index}>
            <th scope="row" className="font-normal">{row.rule.metric}</th><td>{row.baseline?.toPrecision(6)??'Unavailable'}</td>
            <td>{row.candidate?.toPrecision(6)??'Unavailable'}</td><td>{format(row.outcome)}</td>
          </tr>)}</tbody>
        </table></div>}
      </div>}
    </>}
  </section>
}

function SelectedVersion({ version, detail, state, capability, busy, perform, initialEvaluation, initialTest, testSeed, lifecycleOpen, onFinished }: {
  version: LakeVersion; detail: LakeDetails; state: LakeInventory; capability: TrainerAuthority;
  busy: boolean; perform: Operation; initialEvaluation: string; initialTest?: boolean; testSeed?: RegisteredTestSeed; lifecycleOpen?:boolean; onFinished:(id:string)=>void;
}) {
  const [run, setRun] = useState(initialEvaluation)
  const [evaluationOpened,setEvaluationOpened]=useState(!!initialTest||!!initialEvaluation)
  const [selectedEvidence, setSelectedEvidence] = useState('')
  const [reason, setReason] = useState('')
  const evidenceId = selectedEvidence || Object.keys(detail.evaluations)[0] || ''
  const evidence = detail.evaluations[evidenceId]
  const initialization=detail.source.plan.initialization
  const original=initialization?.kind==='imported_safetensors' && state.intake?.find(row=>row.id===initialization.version_id)
  const reservedCampaign=original?state.operational_campaigns?.find(row=>row.anchor.id===original.id&&row.status!=='closed'):undefined
  const reservedSeed:RegisteredTestSeed|undefined=reservedCampaign?{scope:state.scope,runId:detail.source.run_id,
    versionId:version.id,checkpointSha256:version.sha256,task:version.task,snapshot:reservedCampaign.test_snapshot_id,settings:reservedCampaign.settings}:undefined
  const baseline = state.baseline?.version_id === version.id
  const candidate = version.status === 'candidate'
  const assessment = state.assessment?.candidate === version.id && state.assessment.evaluation_id === evidenceId
    ? state.assessment : null
  const verified = detail.verification === 'verified'
  const path = `/versions/${version.id}`
  const actionable = reason.trim().length > 0 && !busy
  const attach = (id: string) => perform(path + '/evidence', { run_id: id })
  function decide(action: string, label: string, values: object = {}) {
    if (window.confirm(label)) void perform(path + '/' + action, { reason, ...values })
  }

  return <article className={panel}>
    <h3 className="font-semibold">Checkpoint information</h3>
    {baseline&&<p className="text-sm text-emerald-200">Scientific baseline</p>}
    {detail.description && <p>{detail.description}</p>}
    <p className={verified ? 'text-emerald-300' : 'text-amber-300'}>{verified ? 'Checkpoint bytes verified' : 'Checkpoint missing or corrupted'}</p>
    {version.compatibility_error && <p>Annotation unavailable · {format(version.compatibility_error)}</p>}
    <dl className="grid gap-2 text-sm sm:grid-cols-2">
      <div><dt>Checkpoint role and epoch</dt><dd>{version.role} · {detail.source.epoch ?? 'Unavailable'}</dd></div>
      <div><dt>Size</dt><dd>{bytes(version.bytes)} bytes</dd></div>
      <div><dt>Registered</dt><dd>{new Date(version.created_at).toLocaleString()}</dd></div>
      <div><dt>Classes</dt><dd>{detail.source.classes.join(', ')}</dd></div>
    </dl>
    <details className="rounded-lg border border-gray-700 p-3 text-sm">
      <summary className="cursor-pointer text-gray-300">Checkpoint identity and lineage</summary>
      <dl className="mt-3 grid gap-3">
        {detail.parent && <div><dt className="text-gray-400">Registered parent</dt><dd><code className="break-all">{detail.parent}</code></dd></div>}
        <div className="break-all"><dt className="text-gray-400">Source training run</dt><dd>{version.run_id}</dd></div>
        <div className="break-all"><dt className="text-gray-400">Checkpoint SHA-256</dt><dd>{version.sha256}</dd></div>
      </dl>
    </details>
    <details><summary>Immutable training provenance</summary><pre className="max-h-80 overflow-auto text-xs">{JSON.stringify(detail.source, null, 2)}</pre></details>
    <details><summary>Lifecycle history</summary>
      <ol className="space-y-1 text-sm">{detail.history.map(event => <li key={event.revision}>
        {new Date(event.at).toLocaleString()} · {format(event.action)}{event.reason ? ` · ${event.reason}` : ''}
      </li>)}</ol>
    </details>
    <details open={initialTest||!!initialEvaluation||undefined} onToggle={event=>{if(event.currentTarget.open)setEvaluationOpened(true)}} className="space-y-3 border-t border-gray-700 pt-3">
      <summary className="cursor-pointer font-semibold">Evaluation evidence</summary>
      <div className="mt-3 space-y-3">
      <p>{version.evaluation_count} of {state.capacity.max_evaluations_per_version} evaluations attached</p>
      {evidence ? <>
        <label>Evaluation <select className={field} value={evidenceId} onChange={event => setSelectedEvidence(event.target.value)}>
          {Object.entries(detail.evaluations).map(([id, entry]) => <option key={id} value={id}>
            {format(entry.result.evaluation.dataset)} · {short(entry.result.run_id)}
          </option>)}
        </select></label>
        <Link className="block underline" to={`/trainer?view=results&run=${evidence.result.run_id}`}>Open attached evaluation results</Link>
        {evidence.result.pixel_metrics?.shape_profile && <MaskShapeResults
          classes={evidence.result.pixel_metrics.classes} profile={evidence.result.pixel_metrics.shape_profile} />}
        <details><summary>Verified observations and provenance</summary>
          <div className="max-h-64 overflow-auto"><table className="w-full text-left text-sm">
            <thead><tr><th scope="col">Metric</th><th scope="col">Observation</th></tr></thead>
            <tbody>{Object.entries(evidence.observations).map(([name, value]) => <tr key={name}>
              <th scope="row" className="font-normal">{detail.metric_catalog.metrics.find(metric => metric.id === name)?.label ?? name}</th><td>{value?.toPrecision(6) ?? 'Unavailable'}</td>
            </tr>)}</tbody>
          </table></div>
          {!!Object.keys(evidence.contributors ?? {}).length && <dl className="grid gap-1 py-2 text-sm">
            {Object.entries(evidence.contributors ?? {}).map(([name, count]) => <div key={name}>
              <dt className="inline">{detail.metric_catalog.metrics.find(metric => metric.id === name)?.label ?? name}</dt>
              <dd className="inline"> · {count}</dd>
            </div>)}
          </dl>}
          <pre className="max-h-48 overflow-auto text-xs">{JSON.stringify(evidence.result.provenance, null, 2)}</pre>
        </details>
      </> : <p>No verified evaluations attached.</p>}
      <form className="flex flex-wrap items-end gap-2" onSubmit={event => { event.preventDefault(); void attach(run) }}>
        <label className="grow">Verified evaluation run ID
          <input className={field} value={run} maxLength={32} onChange={event => setRun(event.target.value.trim())} />
        </label>
        <button className="btn-secondary" disabled={busy || !runId.test(run) || !verified || version.status === 'rejected'}>
          Attach evaluation
        </button>
      </form>
      {evaluationOpened && verified && version.status !== 'rejected' &&
        <DeferredEvaluation authority={capability} detail={detail} comparison={state.comparison} attach={attach} disabled={busy} segmentation={version.task === 'instance_segmentation'}
           initialTest={initialTest||!!reservedSeed} testSeed={reservedSeed??testSeed} onFinished={onFinished}/>}
      </div>
    </details>
    {original && evidence && <ImportedAssessmentPanel key={state.revision+':'+version.id+':'+evidenceId}
      authority={capability} revision={state.revision} version={version.id} intake={original.id}
      name={original.name} evidence={evidenceId} disabled={busy || !verified}
      campaign={candidate?reservedCampaign:undefined} perform={perform}/>}
    <details open={lifecycleOpen||undefined} className="border-t border-gray-700 pt-3">
      <summary className="cursor-pointer font-semibold">Scientific lifecycle</summary>
      <div className="mt-3 space-y-3">
      <p className="text-sm text-gray-400">Baseline and promotion decisions do not load a model for annotation.</p>
      <label>Decision reason<input className={field} value={reason} maxLength={500}
        onChange={event => setReason(event.target.value)} /></label>
      <div className="flex flex-wrap gap-2">
        <button className="btn-secondary" disabled={!actionable || !verified || !evidence || version.status === 'rejected'
          || (baseline && state.baseline?.evaluation_id === evidenceId)}
          onClick={() => decide('baseline', 'Change the scientific baseline?', { evaluation_id: evidenceId, replace: !!state.baseline })}>
          {state.baseline ? 'Replace baseline' : 'Establish baseline'}
        </button>
        <button className="btn-secondary" disabled={busy || !verified || !candidate || baseline || !evidence || !state.baseline}
          onClick={() => void perform(path + '/assessment', { evaluation_id: evidenceId })}>Compare and assess</button>
        <button className="btn-primary" disabled={!actionable || !verified || !assessment?.eligible}
          onClick={() => decide('promote', 'Promote this candidate to active?', { assessment_id: assessment?.id })}>Promote</button>
        <button className="btn-secondary" disabled={!actionable || !candidate || baseline}
          onClick={() => decide('reject', 'Reject this candidate?')}>Reject candidate</button>
        <button className="btn-secondary" disabled={!actionable || !verified || version.status !== 'superseded' || !state.active}
          onClick={() => { if (window.confirm('Roll back to this version?')) void perform('/rollback', { reason, version_id: version.id }) }}>
          Roll back to this version
        </button>
      </div>
      {!state.baseline && <p>Establish a scientific baseline to compare models.</p>}
      {!state.policy && <p>Save a policy to assess promotion eligibility.</p>}
      {assessment && <section aria-label="Promotion assessment">
        <p>{assessment.eligible ? 'Eligible for explicit promotion' : 'Promotion unavailable'} · {format(assessment.comparability.classification)}</p>
        {assessment.prospective && <div className="my-2 rounded border border-gray-600 p-3 text-sm">
          <h4 className="font-semibold">Independent evidence</h4>
          <p>Technical comparison · {format(assessment.prospective.technical.classification)}</p>
          <p>Target independence · {format(assessment.prospective.independence)}. Original retention unknown.</p>
          {!!assessment.prospective.conflicts.length && <p>Conflicts · {assessment.prospective.conflicts.map(format).join(', ')}</p>}
          <p>Missing · {assessment.prospective.missing.map(format).join(', ')}</p>
          <p>Near duplicates remain unchecked. The promotion policy above cannot establish independent evidence.</p>
          <details><summary>Registered ancestry</summary>
            {assessment.prospective.lineages.map((chain,i)=><p key={i} className="break-all">
              {i?'Candidate':'Baseline'} · {chain.join(' ← ')}</p>)}
          </details>
        </div>}
        {!!assessment.comparability.differences.length && <p>{assessment.comparability.differences.map(format).join(', ')}</p>}
        <div className="overflow-auto"><table className="w-full text-left text-sm">
          <thead><tr>{['Metric', 'Baseline', 'Candidate', 'Improvement', 'Outcome'].map(label =>
            <th key={label} scope="col">{label}</th>)}</tr></thead>
          <tbody>{assessment.outcomes.map(row => <tr key={row.rule.metric}>
            <th scope="row">{row.rule.metric}</th><td>{row.baseline?.toPrecision(6) ?? 'Unavailable'}</td>
            <td>{row.candidate?.toPrecision(6) ?? 'Unavailable'}</td><td>{row.improvement?.toPrecision(6) ?? 'Unavailable'}</td>
            <td>{format(row.outcome)}</td>
          </tr>)}</tbody>
        </table></div>
      </section>}
      {lifecycleOpen?<PolicyEditor key={state.policy?.id??'new'} rules={state.policy?.rules??[]} metrics={detail.metric_catalog.metrics} submit={perform} disabled={busy}/>:
        <Link className="block text-sm text-blue-300 underline" to={`/trainer?view=lifecycle&version=${version.id}`}>Open model lifecycle settings and promotion policy</Link>}
      </div>
    </details>
  </article>
}

export function ProjectLake({lifecycleOnly=false}:{lifecycleOnly?:boolean}={}) {
  const [query,setQuery] = useSearchParams()
  const projectPath=useStore(store=>store.datasetPath)
  const [capability, setCapability] = useState<TrainerContext | null>(null)
  const [contextEpoch,setContextEpoch]=useState(0)
  const [state, setState] = useState<LakeInventory | null>(null)
  const [registryFresh,setRegistryFresh]=useState(false)
  const registryRead=useRef<AbortController|null>(null)
  const [detail, setDetail] = useState<LakeDetails | null>(null)
  const [detailRevision,setDetailRevision]=useState(-1)
  const [detailError,setDetailError]=useState('')
  const [selected, setSelected] = useState(query.get('version') ?? '')
  const [drawerPurpose,setDrawerPurpose]=useState<'details'|'annotation'>(query.get('annotation')==='1'?'annotation':'details')
  const location = useLocation()
  const [libraryRefresh,setLibraryRefresh]=useState(0)
  const refreshAfterEvaluation=useCallback(()=>setLibraryRefresh(value=>value+1),[])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [registryError,setRegistryError]=useState('')
  const live = useRef(true)
  const request = useRef(0)
  const writing=useRef(false)

  useEffect(() => {
    live.current = true
    const controller=new AbortController()
    api.getTrainerContext(controller.signal).then(value => {
      if(controller.signal.aborted||!live.current)return
      if(value.history_version===1){
        bindTrainerCache(projectPath,value.project_scope,value.control_token)
        setState(peekTrainerDisplay<LakeInventory>(value.project_scope,'registry')??null)
      }
      setCapability(value);setRegistryFresh(false)
    }).catch(() => { if (!controller.signal.aborted&&live.current) setRegistryError('Project storage is unavailable.') })
    return () => { live.current = false; controller.abort();registryRead.current?.abort();request.current += 1 }
  }, [projectPath])
  const refresh = useCallback(async () => {
    if (!capability) return
    const id = ++request.current
    registryRead.current?.abort()
    const controller=new AbortController()
    registryRead.current=controller
    try {
      const read=async(signal:AbortSignal)=>{
        const updated=await api.getModelLake(capability,signal)
        if(updated.scope!==capability.project_scope)throw new Error('Project changed.')
        return updated
      }
      const updated=capability.history_version===1?await readTrainerDisplay(capability.project_scope,'registry',controller.signal,read):
        await read(controller.signal)
      if (!controller.signal.aborted&&live.current && id === request.current) { setState(updated); setRegistryError('');setRegistryFresh(true) }
    } catch (issue) {
      if (!controller.signal.aborted&&live.current && id === request.current){
        setRegistryError(modelLakeError(issue));setRegistryFresh(false)
        if(capability.history_version===1&&axios.isAxiosError(issue)&&issue.response?.status===403){
          try{
            const next=await api.getTrainerContext(controller.signal,false)
            if(!controller.signal.aborted&&live.current&&id===request.current&&
               (next.project_scope!==capability.project_scope||next.control_token!==capability.control_token)){
              bindTrainerCache(projectPath,next.project_scope,next.control_token)
              setState(null);setDetail(null);setDetailRevision(-1);setSelected('');setCapability(next)
              setContextEpoch(value=>value+1)
            }
          }catch{/* Remain unavailable until a new authoritative context is obtained. */}
        }
      }
    }
  }, [capability,projectPath])

  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!state?.runtime.loading) return
    const timeout = setTimeout(() => void refresh(), 700)
    return () => clearTimeout(timeout)
  }, [state, refresh])
  const selectedVersion = state?.versions.find(version => version.id === selected)
    ?? (((query.has('evaluation')&&!query.has('intake'))||lifecycleOnly)&&!selected
      ? state?.versions.find(version=>version.id===(lifecycleOnly?state?.baseline?.version_id:state?.active))
        ?? state?.versions[0] : undefined)
  const selectedId=selectedVersion?.id
  const openVersion = (id: string,purpose:'details'|'annotation'='details') => {
    if(writing.current)return
    setSelected(id);setDrawerPurpose(purpose);setDetailError('');setError('')
  }
  function closeDetails(){
    if(writing.current)return
    setSelected('');setDetail(null);setDetailRevision(-1);setDetailError('');setError('')
    if(['version','evaluation','test','annotation'].some(key=>query.has(key))){
      const next=new URLSearchParams(query)
      for(const key of ['version','evaluation','test','annotation'])next.delete(key)
      setQuery(next,{replace:true})
    }
  }
  useEffect(() => {
    if (!selectedVersion || !capability || !state || !registryFresh) return
    const controller = new AbortController()
    const version=selectedVersion
    const revision=state.revision
    setDetailError('')
    api.getModelLakeDetails(capability, version.id, controller.signal).then(result => {
      if(controller.signal.aborted)return
      if(result.id!==version.id||result.source.run_id!==version.run_id||result.source.role!==version.role)
        throw new Error('Registered checkpoint identity does not match.')
      setDetail(result);setDetailRevision(revision)
    }).catch(issue => {
      if (!controller.signal.aborted) {
        setDetailRevision(-1)
        setDetailError(modelLakeError(issue))
      }
    })
    return () => controller.abort()
  }, [capability, selectedId, state?.revision,registryFresh])

  const perform: Operation = async (path, values) => {
    if (!state || !capability || writing.current || registryError || !registryFresh) return
    writing.current=true;setBusy(true);setError('')
    try { await api.updateModelLake(capability, path, { ...values, revision: state.revision }) }
    catch (issue) { if (live.current) setError(modelLakeError(issue)) }
    finally {
      if (live.current) { await refresh();setBusy(false) }
      writing.current=false
    }
  }
  const library = !lifecycleOnly&&capability && <TrainerModelLibrary key={capability.project_scope+':'+contextEpoch} scope={capability.project_scope}
    authority={capability} inventory={state} refreshRegistry={refresh} registryBusy={busy} registryFresh={registryFresh} selected={selectedId}
    openVersion={openVersion} refreshToken={libraryRefresh}/>
  if (!state || !capability) return <>
    {registryError&&<p role="alert" className="text-amber-300">{registryError}</p>}
    {library||<section className={panel} aria-label="Trainer library">
      <h2 className="text-xl font-semibold">{lifecycleOnly?'Model lifecycle settings':'Model library'}</h2>
      <p role={registryError?'alert':'status'}>{registryError||'Loading project model library…'}</p>
    </section>}
  </>
  const proposedSeed=location.state?.trainerRegisteredTestSeed as RegisteredTestSeed|undefined
  const testSeed=query.get('test')==='1'&&proposedSeed&&selectedVersion&&
    proposedSeed.scope===capability.project_scope&&proposedSeed.runId===selectedVersion.run_id&&
    proposedSeed.versionId===selectedVersion.id&&proposedSeed.checkpointSha256===selectedVersion.sha256&&
    proposedSeed.task===selectedVersion.task?proposedSeed:undefined
  const verifiedDetail=detail?.id===selectedId?detail:null
  const detailBusy=busy||!!registryError||!registryFresh||!verifiedDetail||detailRevision!==state.revision||!!detailError
  const detailsContent=selectedVersion&&<>
    <div className="min-w-0">
      <h2 className="break-words text-xl font-semibold">{versionName(selectedVersion)}</h2>
      <p className="mt-1 text-sm text-gray-400">{format(selectedVersion.task)} · {selectedVersion.role} checkpoint · {selectedVersion.status}</p>
    </div>
    {query.has('evaluation')&&!query.has('intake')&&<label className="block text-sm">Attach to registered model
      <select className={field} value={selectedVersion.id} disabled={busy} onChange={event=>openVersion(event.target.value)}>
        {state.versions.map(version=><option key={version.id} value={version.id}>{versionName(version)} · {version.role}</option>)}
      </select>
    </label>}
    {detailError&&<p role="alert" className="text-sm text-amber-200">Could not verify model details: {detailError}</p>}
    {!detailError&&(!verifiedDetail||detailRevision!==state.revision)&&<p role="status" className="text-sm text-gray-400">Verifying registered model…</p>}
    {verifiedDetail&&<>
      {!lifecycleOnly&&drawerPurpose==='annotation'?<>
        {verifiedDetail.verification==='verified'&&<p className="text-sm text-emerald-300">Checkpoint bytes verified</p>}
        <AnnotationControls key={selectedVersion.id} state={state} version={selectedVersion} detail={verifiedDetail} busy={detailBusy} perform={perform}/>
      </>:<>
      <div className="flex flex-wrap gap-2">
        <Link className="btn-secondary min-h-10" to={`/trainer?view=results&run=${verifiedDetail.source.run_id}`}>Open source training results</Link>
        {lifecycleOnly&&selectedVersion.status!=='rejected'&&!selectedVersion.compatibility_error&&!detailBusy&&verifiedDetail.verification==='verified'&&
          <Link className="btn-secondary min-h-10" to={`/trainer?view=new&parent=${verifiedDetail.id}`}>Train from this checkpoint</Link>}
      </div>
      <SelectedVersion key={verifiedDetail.id} version={selectedVersion} detail={verifiedDetail} state={state} capability={capability}
        busy={detailBusy} perform={perform} initialEvaluation={query.has('intake')?'':query.get('evaluation')??''}
        initialTest={query.get('test')==='1'} testSeed={testSeed} lifecycleOpen={lifecycleOnly} onFinished={refreshAfterEvaluation}/>
      </>}
    </>}
  </>
  if(lifecycleOnly)return <section className="min-w-0 space-y-4" aria-label="Model lifecycle settings">
    <div className={panel}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div><h2 className="text-xl font-semibold">Model lifecycle settings</h2>
          <p className="mt-1 text-sm text-gray-400">Scientific baseline, comparison policy, explicit promotion and rollback decisions.</p></div>
        <button type="button" className="btn-secondary" disabled={busy} onClick={()=>void refresh()}>Refresh</button>
      </div>
      <p className="text-sm">Scientific baseline · {versionName(state.versions.find(version=>version.id===state.baseline?.version_id))||short(state.baseline?.version_id??null)}</p>
      <p className="text-sm">Active selection · {versionName(state.versions.find(version=>version.id===state.active))||short(state.active)}</p>
      {state.versions.length>0?<label className="block text-sm">Registered model
        <select className={field} value={selectedId??''} disabled={busy} onChange={event=>openVersion(event.target.value)}>
          {state.versions.map(version=><option key={version.id} value={version.id}>{versionName(version)} · {version.role}</option>)}
        </select></label>:<p className="text-sm text-gray-400">Register a verified checkpoint to configure scientific lifecycle decisions.</p>}
    </div>
    {(error||registryError)&&<p role="alert" className="text-amber-300">{error||registryError}</p>}
    <OperationalCampaignPanel key={'campaign:'+state.scope+':'+state.revision} state={state} authority={capability} disabled={busy||!!registryError||!registryFresh} perform={perform}/>
    {detailsContent}
  </section>
  return <>
    {registryError&&<p role="alert" className="text-amber-300">Annotation state is unavailable: {registryError}</p>}
    {error&&!selectedVersion&&<p role="alert" className="text-amber-300">{error}</p>}
    {!registryFresh&&<p role="status" className="text-xs text-gray-400">Previously loaded model state · checking current registry</p>}
    <AnnotationSummary state={state} busy={busy||!!registryError||!registryFresh} openVersion={openVersion} perform={perform} refresh={()=>void refresh()}/>
    <OperationalCampaignPanel key={'campaign:'+state.scope+':'+state.revision} state={state} authority={capability} disabled={busy||!!registryError||!registryFresh} perform={perform}/>
    {library}
    {selectedVersion&&<ModelDetailsDrawer key={drawerPurpose} close={closeDetails} busy={busy} compact={drawerPurpose==='annotation'}>
      {(error||registryError)&&<p role="alert" className="text-amber-300">{error||registryError}</p>}
      {detailsContent}
    </ModelDetailsDrawer>}
    {selected&&!selectedVersion&&<p role="alert">This registered model is not available in the current project. <button className="btn-secondary" onClick={closeDetails}>Dismiss</button></p>}
  </>
}

export default function ModelLakePage() {
  const project = useStore(store => store.datasetPath)
  return <main className="h-full overflow-y-auto bg-gray-900 p-4 text-gray-100 sm:p-6">
    <div className="mx-auto max-w-7xl space-y-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-2xl font-semibold">Model Lake</h1>
        <nav className="flex flex-wrap gap-2" aria-label="Project workspaces">
          <Link className="btn-secondary" to="/trainer">Training runs</Link>
          <AnnotatorLink />
        </nav>
      </header>
      {project ? <ProjectLake key={project} /> : <p>Open a project to use Model Lake.</p>}
    </div>
  </main>
}
