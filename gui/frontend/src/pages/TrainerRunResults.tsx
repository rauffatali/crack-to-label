import { useCallback, useEffect, useRef, useState } from 'react'
import axios from 'axios'
import { Link, useLocation, useSearchParams } from 'react-router-dom'
import TrainerTrainingTrends from '../components/trainer/TrainerTrainingTrends'
import TrainerCumulativeHistory from '../components/trainer/TrainerCumulativeHistory'
import TrainerClassValidation, {TrainerClassMetrics,hasRecordedClassValidation} from '../components/trainer/TrainerClassValidation'
import {AP_DEFINITION,epochMetricLabel} from '../components/trainer/trainerMetricLabels'
import { defaultEvaluationSettings, evaluationSettingFields, EvaluationNumericFields, EvaluationGeometryIssues } from '../components/trainer/EvaluationSettingsFields'
import { api, matchesEvaluationSource, modelLakeError, type TrainerCapabilities, type TrainerEvaluationConfig, type TrainerMetricRow,
  type TrainerResults, type TrainerRun, type TrainerSubmission, type TrainerComparison, type TrainerContext,
  type TrainerLinkedTests, type TrainerTestComparisonRow, unsupportedTrainerRead } from '../api/client'
import {bindTrainerCache,peekTrainerDisplay,saveTrainerDisplay,readTrainerDisplay,trainerGeneration,forgetTrainerCache,useTrainerReadCache} from '../api/trainerReadCache'
import {formatScore,matchesTestCheckpoint,newestTests} from './TrainerTestComparison'
import {labelProfile,labelDevice,useRecordedDeviceLabels} from '../components/trainer/computeLabels'
import {TrainerRefreshButton} from '../components/trainer/TrainerPresentation'
import {useEvaluationCompletion} from '../components/trainer/useEvaluationCompletion'
import {evaluationDraftKey,readEvaluationDraft,readEvaluationReceipt,writeDraft,clearDraft} from '../components/trainer/evaluationDraft'
import {pendingTrainerOperations,validEvaluationSettings} from '../api/trainerPending'
import type {EvaluationGeometryIssue} from '../api/client'

import TrainerEvaluationEvidence, { EvaluationDisclosure } from './TrainerEvaluationEvidence'
import {describe} from './TrainerSubmissionHistory'
import HeldOutSnapshotPicker from '../components/trainer/HeldOutSnapshotPicker'
import ShapeProfileFields, { defaultShapeProfile } from '../components/trainer/ShapeProfileFields'
import { useStore } from '../store'



function number(value: number | null | undefined) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString(undefined, { maximumSignificantDigits: 6 }) : 'Unavailable'
}

function download(filename: string, content: Blob) {
  const url = URL.createObjectURL(content)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function MetricTable({ rows, evaluation = false }: { rows: { label: string; metrics: TrainerMetricRow | null }[]; evaluation?: boolean }) {
  const keys = [...new Set(rows.flatMap(row => Object.keys(row.metrics ?? {})))].sort()
  if (!keys.length) return <p className="text-sm text-gray-400">Metrics unavailable.</p>
  return (
    <table className={`w-full text-left text-sm ${evaluation?'tabular-nums':''}`}>
      <thead className={evaluation?'bg-gray-800/60 text-gray-300':undefined}><tr>
        <th scope="col" className={evaluation?'px-3 py-2':undefined}>Metric</th>
        {rows.map(row => <th scope="col" key={row.label} className={evaluation?'whitespace-nowrap px-3 py-2 text-right':undefined}>{row.label}</th>)}
      </tr></thead>
      <tbody>{keys.map(key => <tr key={key} className="border-t border-gray-700">
        <th scope="row" className={evaluation?'px-3 py-2 font-normal text-gray-300':'py-1 font-normal'}>{evaluation?(scoreNames.find(([name])=>name===key)?.[1]??key):epochMetricLabel(key)}</th>
        {rows.map(row => <td key={row.label} className={evaluation?'px-3 py-2 text-right':undefined}>{number(row.metrics?.[key])}</td>)}
      </tr>)}</tbody>
    </table>
  )
}

function EvaluationForm({ result, scope, follow, initialDataset, initialSnapshot, initialSettings, initialTask, initialRole }: {
  result: Extract<TrainerResults, {kind: 'training'}>; scope: string; follow: (id: string) => void;
  initialDataset?: 'independent_test'; initialSnapshot?: string; initialSettings?: TrainerEvaluationConfig; initialTask?: string; initialRole?: 'best' | 'last';
}) {
  const [capabilities, setCapabilities] = useState<TrainerCapabilities | null>(null)
  const draftKey=evaluationDraftKey(scope,result.run_id,result.output_sha256)
  const origin=JSON.stringify([initialRole,initialDataset,initialSnapshot,initialSettings])
  const [restored]=useState(()=>{
    const draft=readEvaluationDraft(draftKey)
    const sameEntry=draft&&(!initialRole||initialRole===draft.role)&&(!initialDataset||initialDataset===draft.dataset)
    return draft&&(draft.origin===origin||sameEntry&&!initialSnapshot&&!initialSettings)?draft:null
  })
  const [role, setRole] = useState<'best' | 'last'>(restored&&result.checkpoints[restored.role]?restored.role:initialRole ?? (result.checkpoints.best ? 'best' : 'last'))
  const labels = useStore(store => store.labels)
  const segmentation = result.provenance.model_identity.architecture_head === 'instance_segment'
  const comparable = initialSettings && initialTask === (segmentation ? 'instance_segmentation' : 'object_detection')
  const [settings, setSettings] = useState<TrainerEvaluationConfig>(() => restored?.settings??(comparable ? { ...initialSettings! } : ({
    ...defaultEvaluationSettings, ...(segmentation ? { max_detections: 32, shape_metrics: defaultShapeProfile(labels) } : {}),
  })))
  const [snapshotBusy, setSnapshotBusy] = useState(false)
  const [device, setDevice] = useState(restored?.device??'cpu')
  const [dataset, setDataset] = useState<'training_validation' | 'independent_test'>(restored?.dataset??initialDataset ?? 'training_validation')
  const [snapshot, setSnapshot] = useState(restored?.snapshot??initialSnapshot ?? '')
  const [geometryIssues,setGeometryIssues]=useState<EvaluationGeometryIssue[]>([])
  const [saved,setSaved]=useState(false)
  const [receiptId,setReceiptId]=useState(()=>readEvaluationReceipt(draftKey))
  const [recovering,setRecovering]=useState(Boolean(receiptId))
  const live=useRef<AbortController|null>(null)
  useEffect(()=>{
    const controller=new AbortController();live.current=controller
    return()=>controller.abort()
  },[])
  useEffect(()=>{setGeometryIssues([])},[snapshot,dataset,role])
  const [approved, setApproved] = useState<Awaited<ReturnType<typeof api.getTrainerApprovedImages>> | null>(null)
  const [members, setMembers] = useState<string[]>(restored?.members??[])
  useEffect(()=>{
    if(validEvaluationSettings(settings))setSaved(writeDraft(draftKey,{origin:restored?.origin??origin,role,dataset,snapshot,device,settings,members}))
    else setSaved(false)
  },[draftKey,origin,role,dataset,snapshot,device,settings,members])
  function changeSnapshot(value:string){
    setSnapshot(value)
    if(validEvaluationSettings(settings))setSaved(writeDraft(draftKey,{origin:restored?.origin??origin,role,dataset,snapshot:value,device,settings,members}))
  }
  const sourceIds = new Set([...result.provenance.split_plan.train_member_ids, ...result.provenance.split_plan.validation_member_ids])
  const modernTest = capabilities?.held_out_evaluation_version === 1
  const independentChoices = approved?.items.filter(item => !sourceIds.has(item.stable_image_id)) ?? []
  useEffect(() => {
    if (dataset !== 'independent_test' || !capabilities || modernTest) return
    let current = true
    api.getTrainerApprovedImages().then(value => {
      if (current) setApproved(value)
    }).catch(() => { if (current) setError('Approved evaluation images could not be loaded.') })
    return () => { current = false }
  }, [dataset, capabilities, modernTest])
  const [receipt, setReceipt] = useState<TrainerSubmission | null>(null)
  const [posting, setPosting] = useState(false)
  const [error, setError] = useState('')
  const profile = result.provenance.execution_profile ?? ''
  const devices = capabilities?.profiles[profile] ?? []
  const active = receipt && ['preparing', 'running', 'cancel_requested','run_associated','preparation_unverified','requires_intervention'].includes(receipt.status)
  const locked=posting||recovering||!!active
  const verifyReceipt=(value:TrainerSubmission,id:string)=>{
    if(value.submission_id!==id||value.scope_id!==scope||value.kind!=='evaluation'||value.model_version_id||
      (value.evaluation_source_run_id!==undefined&&value.evaluation_source_run_id!==result.run_id)||
      (capabilities?.evaluation_geometry_version===1&&value.evaluation_source_run_id!==result.run_id))
      throw new Error('Evaluation receipt identity mismatch.')
    return value
  }
  useEffect(() => {
    let current = true
    api.getTrainerCapabilities().then(value => {
      if (current && value.project_scope === scope) setCapabilities(value)
    }).catch(() => { if (current) setError('Evaluation capability could not be checked.') })
    return () => { current = false }
  }, [scope])
  const [statusRetry,setStatusRetry]=useState(0)
  useEffect(()=>{
    if(!capabilities||!receiptId||!recovering)return
    const controller=new AbortController()
    void api.getTrainerSubmission(capabilities,receiptId,false,controller.signal).then(value=>{
      if(controller.signal.aborted)return
      setReceipt(verifyReceipt(value,receiptId));setRecovering(false);setError('')
    }).catch(issue=>{
      if(controller.signal.aborted)return
      const pending=pendingTrainerOperations(scope).some(item=>item.intent.submission_id===receiptId)
      if(axios.isAxiosError(issue)&&issue.response?.status===404&&!pending){
        clearDraft(draftKey?draftKey+':receipt':null);setReceiptId('');setRecovering(false)
      }else setError('Saved evaluation status could not be verified. Check Training runs or retry status.')
    })
    return()=>controller.abort()
  },[capabilities,receiptId,recovering,statusRetry])
  useEffect(() => {
    if (!capabilities || !receipt || !active||['requires_intervention','preparation_unverified'].includes(receipt.status)) return
    const controller=new AbortController()
    const timeout = setTimeout(async () => {
      try {
        const updated = verifyReceipt(await api.getTrainerSubmission(capabilities, receipt.submission_id,false,controller.signal),receipt.submission_id)
        if (controller.signal.aborted) return
        setReceipt(updated);setError('')
        if (updated.run_id && updated.run_id !== receipt.run_id) follow(updated.run_id)
      } catch {
        if (!controller.signal.aborted) {
          setError('Evaluation status is temporarily unavailable.')
          setReceipt({ ...receipt })
        }
      }
    }, 1200)
    return () => { controller.abort(); clearTimeout(timeout) }
  }, [capabilities, receipt, active, follow])

  if (!result.checkpoints.best && !result.checkpoints.last) return <p>Evaluation requires a verified checkpoint.</p>
  return <form className="space-y-3" onSubmit={async event => {
    event.preventDefault()
    if (!capabilities || locked || snapshotBusy || !devices.includes(device) || !result.checkpoints[role] || result.checkpoints[role]?.availability === 'reclaimed') return
    setPosting(true)
    setError('');setGeometryIssues([])
    const signal=live.current?.signal
    try {
      const snapshot_id = dataset === 'independent_test' ? (modernTest
        ? snapshot : approved ? await api.prepareTrainerSnapshot(approved.inventory_token, members) : undefined) : undefined
      if(signal?.aborted)return
      if(dataset==='independent_test'&&snapshot_id&&capabilities.evaluation_geometry_version===1){
        const diagnostic=await api.getEvaluationGeometry(capabilities,result.run_id,snapshot_id,signal)
        if(signal?.aborted)return
        if(diagnostic.issues.length){setGeometryIssues(diagnostic.issues);return}
      }
      const { shape_metrics, ...baseSettings } = settings
      const evaluationSettings = capabilities.shape_evaluation_version === 1 && segmentation && shape_metrics
        ? { ...baseSettings, shape_metrics } : baseSettings
      let reservedId=''
      const value = await api.submitTrainerEvaluation(capabilities, {
        submission_id: crypto.randomUUID().replace(/-/g, ''), source_run_id: result.run_id,
        checkpoint_role: role, dataset, ...(snapshot_id ? { snapshot_id } : {}), device, profile, settings: evaluationSettings,
      },id=>{reservedId=id;writeDraft(draftKey?draftKey+':receipt':null,id)})
      if(signal?.aborted)return
      setReceipt(verifyReceipt(value,reservedId||value.submission_id));setReceiptId(value.submission_id)
      if (value.run_id) follow(value.run_id)
    } catch (issue) { if(!signal?.aborted)setError(modelLakeError(issue)) }
    finally { if(!signal?.aborted)setPosting(false) }
  }}>
    <h3 className="font-semibold">Evaluate checkpoint</h3>
    {saved&&<p className="text-xs text-gray-400">{restored?'Evaluation draft restored · Changes saved locally.':'Evaluation draft saved locally.'}</p>}
    {comparable && <p className="text-xs text-blue-200">Evaluation settings initialized from the selected comparison group. Changes create a separate group.</p>}
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      <label>Checkpoint <select className="input block" aria-label="Checkpoint" value={role} disabled={locked||snapshotBusy} onChange={event => setRole(event.target.value as 'best' | 'last')}>
        <option value="best" disabled={!result.checkpoints.best}>Best</option>
        <option value="last" disabled={!result.checkpoints.last}>Last</option>
      </select></label>
      <label>Dataset <select className="input block" aria-label="Evaluation dataset" value={dataset} disabled={locked||snapshotBusy}
        onChange={event => setDataset(event.target.value as 'training_validation' | 'independent_test')}>
        <option value="training_validation">Training validation set ({result.provenance.split_plan.validation_member_ids.length} images)</option>
        <option value="independent_test">Held-out test set</option>
      </select></label>
      <div>Execution profile <p title={profile}>{labelProfile(profile)}</p></div>
      <label>Device <select className="input block" value={device} disabled={locked||snapshotBusy} onChange={event => setDevice(event.target.value)}>
        {!devices.length && <option value="cpu">Unavailable</option>}
        {devices.map(id => <option key={id} value={id}>{labelDevice(id,capabilities?.devices)}</option>)}
      </select></label>
      <EvaluationNumericFields segmentation={segmentation} settings={settings} onChange={setSettings} disabled={locked||snapshotBusy}/>
    </div>
    {segmentation && capabilities?.shape_evaluation_version === 1 && <>
      <ShapeProfileFields labels={labels} value={settings.shape_metrics}
        onChange={shape_metrics => setSettings(old => ({ ...old, shape_metrics }))} disabled={locked||snapshotBusy} />
      <p className="text-xs text-gray-400">Native masks are memory-bounded. The initial maximum of 32 detections fits the existing 4-megapixel mask budget; increase it only when the image size permits. This setting also affects AP.</p>
    </>}
    {dataset === 'independent_test' && modernTest && <HeldOutSnapshotPicker scope={scope} capability={capabilities??undefined}
      draftKey={draftKey} excluded={[...sourceIds]} value={snapshot} onChange={changeSnapshot} onBusyChange={setSnapshotBusy} disabled={locked}
      limit={result.provenance.recipe_profile === 'cpu-smoke-v1' ? 62 : 95} />}
    {dataset === 'independent_test' && capabilities && !modernTest && <fieldset className="space-y-2" disabled={locked}>
      <legend>Approved test images</legend>
      {!approved ? <p>Loading approved images…</p> : independentChoices.length === 0 ?
        <p>No approved images outside the source training and validation splits are available.</p> :
        <ul className="max-h-52 overflow-auto">{independentChoices.map(item => <li key={item.stable_image_id}>
          <label><input type="checkbox" className="mr-2" checked={members.includes(item.stable_image_id)}
            onChange={event => setMembers(event.target.checked ? [...members, item.stable_image_id] :
              members.filter(id => id !== item.stable_image_id))} />{item.normalized_rel_path}</label>
        </li>)}</ul>}
    </fieldset>}
    <p className="text-sm text-gray-400">Evaluation uses FP32 and the selected immutable image and annotation data.</p>
    <button className="btn-primary" disabled={locked || snapshotBusy || !devices.includes(device) || !result.checkpoints[role] || result.checkpoints[role]?.availability === 'reclaimed'
      || (dataset === 'independent_test' && (modernTest ? !/^[0-9a-f]{64}$/.test(snapshot) : !members.length))}>{dataset==='independent_test'?'Start test evaluation':'Start validation evaluation'}</button>
    {posting&&<p role="status" className="text-xs text-gray-400">{dataset==='independent_test'?'Checking held-out test geometry and preparing evaluation…':'Preparing validation evaluation…'}</p>}
    {recovering&&<button type="button" className="btn-secondary text-xs" onClick={()=>setStatusRetry(value=>value+1)}>Retry saved evaluation status</button>}
    <EvaluationGeometryIssues issues={geometryIssues}/>
    {active && receipt && !receipt.run_id && <button type="button" className="btn-secondary ml-2"
      onClick={async () => {
        if (!capabilities) return
        try { setReceipt(await api.getTrainerSubmission(capabilities, receipt.submission_id, true)) }
        catch { setError('Cancellation could not be confirmed.') }
      }}>Cancel preparation</button>}
    {receipt && <p role="status">Evaluation {receipt.status.replace(/_/g, ' ')}{receipt.error && ` · ${describe(receipt.error)} (${receipt.error})`}</p>}
    {receipt?.run_id&&<Link className="block text-sm underline" to={`/trainer?view=${receipt.status==='finished'?'results':'runs'}&run=${receipt.run_id}`}>Open saved evaluation</Link>}
    {error && <p role="alert">{error}</p>}
  </form>
}

function evaluationRows(result: Extract<TrainerResults, {kind: 'evaluation'}>) {
  return [{ label: 'Box', metrics: result.metrics.box }, { label: 'Mask', metrics: result.metrics.mask }]
    .filter(row => row.metrics !== null)
}

function EvaluationDetails({ result, scope, peers }: {
  result: Extract<TrainerResults, {kind: 'evaluation'}>; scope: string; peers: TrainerRun[];
}) {
  const [comparison, setComparison] = useState<TrainerComparison | null>(null)
  const [message, setMessage] = useState('')
  const pending = useRef<AbortController | null>(null)
  useEffect(() => () => pending.current?.abort(), [])
  const other = comparison?.other.kind === 'evaluation' ? comparison.other : null
  const candidates = peers.filter(run => run.run_id !== result.run_id && run.state === 'SUCCEEDED' &&
    ((!!result.evaluation.source_run_id && run.evaluation_source_run_id === result.evaluation.source_run_id) ||
      (result.evaluation.dataset==='independent_test' && run.evaluation_dataset==='independent_test' &&
        ((!!result.evaluation.intake_id && !!run.evaluation_source_run_id) ||
         (result.provenance.initialization?.kind==='imported_safetensors' && !!result.evaluation.source_run_id &&
          run.evaluation_intake_id===result.provenance.initialization.version_id)))))
  const datasetLabel = result.evaluation.dataset === 'independent_test' ? 'Held-out test set' : 'Training validation set'
  const {metrics,evaluation}=result
  return <>
    <section className="min-w-0 space-y-3" aria-label="Evaluation summary">
      <h3 className="text-lg font-semibold">Evaluation summary</h3>
      <ValueGrid values={[
        ['Dataset',datasetLabel],['Checkpoint',evaluation.intake_id?'Imported SafeTensors':evaluation.checkpoint_role==='best'?'Best':'Last'],
        ['Images',metrics.images],['Instances',metrics.instances],
        ['Evaluation duration',number(metrics.duration_ms/1000)+' s'],['Execution time',duration(result.elapsed_seconds)],
      ]}/>
    </section>
    {metrics.instances ? <>
      {metrics.box&&<Scores title="Bounding-box performance" final={scoreNames.map(([key])=>metrics.box?.[key])} evaluated/>}
      {metrics.mask&&<Scores title="Mask performance" final={scoreNames.map(([key])=>metrics.mask?.[key])} evaluated/>}
      {!metrics.box&&!metrics.mask&&<p className="text-sm text-gray-400">Metrics unavailable.</p>}
    </>:<p className="rounded-md border border-gray-700 p-3 text-sm text-gray-400">Instance metrics are unavailable for a dataset with zero targets.</p>}
    <section className="min-w-0 space-y-3" aria-label="Per-class metrics">
      <h3 className="text-sm font-semibold">Per-class metrics</h3>
      <TrainerClassMetrics rows={metrics.classes} segmentation={result.provenance.model_identity.architecture_head==='instance_segment'||metrics.mask!==null} context="evaluation"/>
    </section>
    <TrainerEvaluationEvidence charts={result.metrics.charts} labels={result.population?.labels ?? []}
      pixels={result.pixel_metrics?.classes} shapeProfile={result.pixel_metrics?.shape_profile} />
    <EvaluationDisclosure title="Evaluation settings">
      <dl className="grid min-w-0 grid-cols-2 gap-3 text-sm sm:grid-cols-3 lg:grid-cols-4">
        {result.pixel_metrics && <div><dt>Pixel confidence</dt><dd>{(evaluation.settings.pixel_confidence_ppm??evaluation.settings.confidence_ppm)/1e6}</dd></div>}
        {evaluationSettingFields.map(([key,label])=><div key={key} className="min-w-0 rounded-md bg-gray-800/60 p-3">
          <dt className="text-xs text-gray-400">{label}</dt>
          <dd className="mt-1 font-medium tabular-nums">{number(evaluation.settings[key]/(key.endsWith('_ppm')?1e6:1))}</dd>
        </div>)}
        <div className="min-w-0 rounded-md bg-gray-800/60 p-3"><dt className="text-xs text-gray-400">Precision</dt><dd className="mt-1 font-medium">{evaluation.settings.precision.toUpperCase()}</dd></div>
      </dl>
    </EvaluationDisclosure>
    <EvaluationDisclosure title="Checkpoint and dataset identities">
      <dl className="space-y-3 text-sm">
        <div><dt className="text-xs text-gray-400">Checkpoint SHA-256</dt><dd className="mt-1 break-all font-mono text-xs">{evaluation.checkpoint_sha256}</dd></div>
        {evaluation.selection&&<div><dt className="text-xs text-gray-400">Held-out test snapshot</dt><dd className="mt-1 break-all font-mono text-xs">{evaluation.selection.snapshot_id}</dd></div>}
      </dl>
    </EvaluationDisclosure>
    {candidates.length > 0 && <section className="min-w-0 space-y-3 rounded-lg border border-gray-700 bg-gray-900/35 p-3 sm:p-4" aria-label="Compare evaluations">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h3 className="text-sm font-semibold">Compare evaluations</h3>
        <label className="flex w-full min-w-0 flex-col gap-1 text-xs text-gray-400 sm:w-72">Compare with <select className="input" defaultValue="" onChange={async event => {
      const id = event.target.value
      pending.current?.abort()
      setComparison(null)
      setMessage('')
      if (!id) return
      const controller = new AbortController()
      pending.current = controller
      try {
        const selected = await api.getTrainerComparison(scope, result.run_id, id, controller.signal)
        if (!controller.signal.aborted) setComparison(selected)
      } catch {
        if (!controller.signal.aborted) setMessage('The comparison result is unavailable.')
      }
    }}><option value="">Select an evaluation</option>
      {candidates.map(run => <option key={run.run_id} value={run.run_id}>{new Date(run.created_at).toLocaleString()} · {run.run_id.slice(0, 8)}</option>)}
        </select></label>
      </div>
      {message && <p role="status" className="text-sm text-gray-400">{message}</p>}
      {comparison?.comparison_kind==='adaptation'&&
        <p className="text-xs text-amber-200">Technical comparison only. Acquisition independence and original-domain retention remain unverified. Not eligible for adoption or promotion.</p>}
      {comparison?.classification === 'environment_differences' &&
        <p className="text-sm text-amber-200">Environment differences: {comparison.differences.map(value => value.replace(/_/g, ' ')).join(', ')}.</p>}
      {other && (comparison?.classification === 'incompatible' ?
        <p className="text-sm text-amber-200">Incompatible evaluations: {comparison.differences.map(value => value.replace(/_/g, ' ')).join(', ')}.</p> :
        <div className="overflow-x-auto rounded-md border border-gray-700"><MetricTable evaluation rows={[result, other].flatMap(item => evaluationRows(item).map(row => ({
          ...row, label: `${item.evaluation.checkpoint_role??'Imported'} ${row.label.toLowerCase()}`,
        })))} /></div>)}
    </section>}
  </>
}

type ResultTab = 'overview' | 'trends' | 'evaluation' | 'checkpoints' | 'configuration'
type LoadedResult = {scope: string; run: TrainerRun; result: TrainerResults}
export type ResultEvaluationSeed = {
  scope: string; runId: string; snapshot?: string; settings?: TrainerEvaluationConfig; task?: string
}

function duration(value: number | null | undefined) {
  if (value == null || !Number.isFinite(value) || value < 0) return 'Unavailable'
  const seconds = Math.round(value)
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor(seconds % 3600 / 60)
  return [hours ? `${hours}h` : '', minutes ? `${minutes}m` : '', `${seconds % 60}s`].filter(Boolean).join(' ')
}

function bytes(value: number) {
  return value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(2)} MiB` : `${value.toLocaleString()} bytes`
}

function taskName(head: string) {
  return head === 'instance_segment' ? 'Instance segmentation' : head === 'detect' ? 'Object detection' : head.replace(/_/g, ' ')
}

function ValueGrid({ values }: { values: [string, React.ReactNode][] }) {
  return <dl className="grid min-w-0 grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-6">
    {values.map(([label,value]) => <div key={label} className="min-w-0 rounded-md border border-gray-700 bg-gray-900/45 p-3">
      <dt className="text-xs leading-5 text-gray-400">{label}</dt>
      <dd className="mt-1 break-words text-lg font-semibold tabular-nums">{value}</dd>
    </div>)}
  </dl>
}

const scoreNames = [['precision', 'Precision'], ['recall','Recall'], ['map50','AP50'], ['map50_95','AP']] as const
const epochScoreKeys = ['precision','recall','mAP50','mAP50-95'] as const

function Scores({ title, final, best, evaluated = false, evaluationLabel }: {
  title: string; final: (number|null|undefined)[]; best?: (number|null|undefined)[]; evaluated?: boolean; evaluationLabel?:string
}) {
  return <section className="rounded-lg border border-gray-700 bg-gray-900/35 p-4 min-w-0">
    <div className="flex flex-wrap items-baseline justify-between gap-2">
      <h3 className="text-sm font-semibold">{title}</h3>
      <p className="text-xs text-gray-400">{evaluated ? evaluationLabel??'Verified evaluation' : 'Training validation · final epoch'}</p>
    </div>
    <dl className="mt-3 grid grid-cols-2 gap-3 lg:grid-cols-4">
      {scoreNames.map(([,label],index)=><div key={label} className="min-w-0 rounded-md bg-gray-800/60 p-3">
        <dt className="text-xs text-gray-400">{label}</dt>
        <dd className="mt-1 font-semibold tabular-nums text-xl">{number(final[index])}</dd>
        {best && <dd className="mt-1 text-xs text-gray-400">Best checkpoint: <span className="text-gray-200 tabular-nums">{number(best[index])}</span></dd>}
      </div>)}
    </dl>
  </section>
}

function LinkedHeldOutEvaluations({authority,result,onEvaluate}: {
  authority:TrainerContext;result:Extract<TrainerResults,{kind:'training'}>;onEvaluate:()=>void
}){
  const scope=authority.project_scope, source=result.run_id
  const prefix='linked-tests:'+source+':'
  const [page,setPage]=useState<TrainerLinkedTests|null>(()=>peekTrainerDisplay(scope,prefix+'view')??null)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const request=useRef<AbortController|null>(null)
  const pageRef=useRef(page)
  const generation=useTrainerReadCache(store=>store.generation)
  const lastGeneration=useRef(generation)
  const load=useCallback(async(cursor:string|null)=>{
    request.current?.abort()
    const controller=new AbortController()
    request.current=controller
    setBusy(true);setError('')
    const observed=trainerGeneration()
    const base=cursor?pageRef.current:null
    const publish=(value:TrainerLinkedTests)=>{
      if(controller.signal.aborted||observed!==trainerGeneration())return
      const merged=base?{...value,
        items:[...new Map([...base.items,...value.items].map(row=>[row.evaluation_run_id,row])).values()],
        validation_items:[...new Map([...(base.validation_items??[]),...(value.validation_items??[])].map(row=>[row.evaluation_run_id,row])).values()],
        unavailable:[...new Map([...base.unavailable,...value.unavailable].map(row=>[row.evaluation_run_id,row])).values()],
        evaluation_pending:base.evaluation_pending||value.evaluation_pending}:value
      pageRef.current=merged;setPage(merged)
      saveTrainerDisplay(scope,prefix+'view',merged,observed)
    }
    try{
      const fetch=(backfill:boolean)=>readTrainerDisplay(scope,prefix+(cursor??'first')+':'+backfill,controller.signal,
        signal=>api.getTrainerLinkedTests(authority,source,cursor,backfill,signal))
      let value=await fetch(false)
      if(controller.signal.aborted||observed!==trainerGeneration())return
      publish(value)
      if(value.pending_summaries){
        value=await fetch(true)
        publish(value)
      }
    }catch(issue){
      if(!controller.signal.aborted&&observed===trainerGeneration()){
        pageRef.current=null;setPage(null)
        setError(modelLakeError(issue))
      }
    }finally{if(!controller.signal.aborted)setBusy(false)}
  },[authority,scope,source,prefix])
  useEffect(()=>{
    // A project or mutation invalidation fences both the page request and
    // previously loaded evaluation rows, including deleted evidence.
    if(lastGeneration.current!==generation){
      lastGeneration.current=generation
      pageRef.current=null;setPage(null)
    }
    void load(null)
    return()=>request.current?.abort()
  },[load,generation])
  const refreshResults=useCallback(()=>void load(null),[load])
  const {activity,statusError}=useEvaluationCompletion(authority,!!page?.evaluation_pending,busy,refreshResults,source)
  const matches=(row:TrainerTestComparisonRow)=>
    row.source_output_sha256===result.output_sha256&&
    matchesTestCheckpoint(row,source,row.checkpoint_role,result.checkpoints[row.checkpoint_role]?.sha256,result.output_sha256)
  const tests=newestTests((page?.items??[]).filter(row=>row.dataset!=='training_validation'&&matches(row)))
  const validations=newestTests((page?.validation_items??[]).filter(row=>row.dataset==='training_validation'&&matches(row)))
  const recordedClasses=hasRecordedClassValidation(result)
  const latestForRoles=(rows:TrainerTestComparisonRow[])=>(['best','last'] as const).flatMap(role=>{
    const row=rows.find(item=>item.checkpoint_role===role)
    return row?[row]:[]
  })
  const linkedValidationClasses=latestForRoles(validations).some(row=>!!row.instance_classes?.length)
  const excluded=(page?.unavailable.length??0)+(page?.items.length??0)+(page?.validation_items?.length??0)-tests.length-validations.length
  const evidenceLink=(row:TrainerTestComparisonRow)=><Link className="btn-secondary text-xs" to={`/trainer?view=results&run=${row.evaluation_run_id}`}>View evaluation evidence</Link>
  const renderEvidence=(rows:TrainerTestComparisonRow[],validation:boolean)=>{
    const label=validation?'Checkpoint validation':'Held-out test'
    const latest=latestForRoles(rows)
    const older=rows.filter(row=>!latest.some(item=>item.evaluation_run_id===row.evaluation_run_id))
    return <section className="panel min-w-0 space-y-3 p-4" aria-label={validation?'Linked validation evaluations':'Linked held-out evaluations'}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div><h3 className="font-semibold text-blue-300">{label} performance</h3>
          <p className="text-xs text-gray-400">{validation?'Separate evaluations of retained checkpoints on the original training validation set.':'Latest loaded retained evaluation for each exact checkpoint on the held-out test set.'} These are not epoch metrics.</p></div>
        {!validation&&<TrainerRefreshButton label="Refresh test results" disabled={busy} onRefresh={refreshResults}/>}
      </div>
      {validation&&!recordedClasses&&linkedValidationClasses&&<p className="text-xs text-gray-400">Original per-class epoch scores were not retained. These results come from separate checkpoint validation, not the original training epochs.</p>}
      {!validation&&<>
        {busy&&!page&&<p role="status" className="text-xs text-gray-400">Reading linked evaluation evidence…</p>}
        {page?.evaluation_pending&&<p role="status" className="text-sm text-sky-300">Evaluation in progress{activity?` · ${activity.dataset==='training_validation'?'Training validation set':'Held-out test set'} · ${activity.checkpoint_role} checkpoint`:''} · Results update after completion.</p>}
        {statusError&&<p role="alert" className="text-xs text-amber-200">Evaluation status is temporarily unavailable.</p>}
        {error&&<p role="alert" className="text-sm text-amber-200">Linked evaluations could not be read: {error}</p>}
        {!!excluded&&<p role="status" className="text-xs text-amber-200">{excluded} evaluation record(s) could not be verified or matched to this checkpoint and are excluded.</p>}
      </>}
      {!error&&page&&!rows.length&&<p className="text-sm text-gray-400">{page.next_after_run_id?`No matched ${label.toLowerCase()} evidence on this page.`:`No verified ${label.toLowerCase()} evaluation retained for this training run.`}</p>}
      {latest.map(row=><article key={row.evaluation_run_id} className="min-w-0 space-y-2 rounded-md border border-gray-700 p-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0"><h4 className="font-medium">{row.checkpoint_role==='best'?'Best checkpoint':'Last checkpoint'}</h4>
            <p className="text-xs text-gray-400">{row.verification==='recorded'?'Recorded evaluation':'Verified evaluation'} · {row.images} images · {new Date(row.created_at).toLocaleString()}</p>
            <p className="text-xs text-gray-400 break-words">Snapshot {row.snapshot_id.slice(0,12)} · Group {row.comparison_group.slice(0,12)} · {row.settings.image_size}px</p></div>
          {evidenceLink(row)}
        </div>
        {!row.box&&!row.mask&&<p className="text-sm text-gray-400">No instance performance metrics available for this evaluation.</p>}
        {row.box&&<Scores title={label+' bounding-box performance'} final={scoreNames.map(([key])=>row.box?.[key])} evaluated evaluationLabel={row.verification==='recorded'?'Recorded evaluation evidence':'Verified evaluation evidence'}/>}
        {row.mask&&<Scores title={label+' mask performance'} final={scoreNames.map(([key])=>row.mask?.[key])} evaluated evaluationLabel={row.verification==='recorded'?'Recorded evaluation evidence':'Verified evaluation evidence'}/>}
        {!!row.instance_classes?.length&&<TrainerClassMetrics rows={row.instance_classes} segmentation={row.task==='instance_segmentation'||row.mask!==null} context="evaluation"/>}
      </article>)}
      {!!older.length&&<details className="rounded-md border border-gray-700 p-3">
        <summary className="cursor-pointer font-medium text-sm">Previous {label.toLowerCase()} evaluations ({older.length})</summary>
        <ul className="mt-2 space-y-2">{older.map(row=><li key={row.evaluation_run_id} className="flex flex-wrap items-center justify-between gap-2 border-t border-gray-800 pt-2">
          <span className="text-sm">{row.checkpoint_role==='best'?'Best':'Last'} checkpoint · {row.images} images · {new Date(row.created_at).toLocaleString()}
            <span className="block text-xs text-gray-400">Box AP {formatScore(row.box?.map50_95)}{row.mask?` · Mask AP ${formatScore(row.mask.map50_95)}`:''} · Group {row.comparison_group.slice(0,12)}</span></span>
          {evidenceLink(row)}
        </li>)}</ul>
      </details>}
      {!validation&&page?.next_after_run_id&&<button type="button" className="btn-secondary text-sm" disabled={busy} onClick={()=>void load(page.next_after_run_id)}>Load more linked evaluations</button>}
      {rows.length>0&&<p className="text-xs text-gray-400">Open the evaluation to verify retained artifacts and inspect full settings, metrics and evidence.</p>}
    </section>
  }
  return <>
    {(recordedClasses||((page||error)&&!linkedValidationClasses))&&<TrainerClassValidation result={result} onEvaluate={onEvaluate}/>}
    {page?.validation_items!==undefined&&renderEvidence(validations,true)}{renderEvidence(tests,false)}
  </>
}

function Overview({ result, run, changeTab, authority }: {
  result: TrainerResults; run: TrainerRun; changeTab: (tab: ResultTab) => void;authority:TrainerContext|null
}) {
  const provenance = result.provenance
  if (result.kind === 'evaluation') {
    const evaluation = result.evaluation, metrics = result.metrics
    return <div className="space-y-4">
      <ValueGrid values={[
        ['Dataset',evaluation.dataset === 'independent_test'?'Held-out test set':'Training validation set'],
        ['Checkpoint',evaluation.intake_id?'Imported SafeTensors':evaluation.checkpoint_role === 'best'?'Best':'Last'],
        ['Images',metrics.images], ['Instances',metrics.instances],
        ['Evaluation duration',duration(metrics.duration_ms/1000)],
        ['Execution time',duration(result.elapsed_seconds)],
      ]}/>
      {metrics.instances>0 ? <>
        {metrics.mask && <Scores title="Mask performance" final={scoreNames.map(([key])=>metrics.mask?.[key])} evaluated />}
        {metrics.box && <Scores title="Bounding-box performance" final={scoreNames.map(([key])=>metrics.box?.[key])} evaluated />}
      </> : <p className="text-sm text-gray-400">Instance metrics are unavailable for a dataset with zero targets.</p>}
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn-primary" onClick={()=>changeTab('evaluation')}>Inspect evaluation evidence</button>
        {evaluation.intake_id ? <p className="break-all">Imported weights {evaluation.intake_id}</p> : <Link to={`/trainer?view=results&run=${evaluation.source_run_id}`} className="btn-secondary">Open source training results</Link>}
      </div>
      <p className="text-sm text-gray-400">Evaluation belongs to this exact checkpoint and dataset. Independent test results are distinct from training validation.</p>
    </div>
  }
  const best = result.kind === 'training' ? result.best : null
  const final = result.final
  const hasMetrics = Boolean(final && Object.keys(final).some(key=>key!=='epoch'&&key!=='time'))
  return <div className="space-y-4">
    <ValueGrid values={[
      ['Best checkpoint epoch',result.kind==='training'?number(result.checkpoints.best?.epoch==null?undefined:result.checkpoints.best.epoch+(result.continuation?.source_epoch??0)):'Unavailable'],
      ['Completed epochs',`${run.progress.completed} / ${provenance.training_config.epochs}`],
      ['Framework training time',result.kind==='training'?duration(result.training_duration_ms==null?null:result.training_duration_ms/1000):'Unavailable'],
      ['Execution time',duration(result.elapsed_seconds)],
      ['Training images',provenance.split_plan.train_member_ids.length],
      ['Validation images',provenance.split_plan.validation_member_ids.length],
    ]}/>
    {(['M','B'] as const).map(suffix=>{
      const keys = epochScoreKeys.map(key=>`metrics/${key}(${suffix})`)
      if (!keys.some(key=>(final&&key in final)||(best&&key in best))) return null
      return <Scores key={suffix} title={suffix==='M'?'Mask performance':'Bounding-box performance'}
        final={keys.map(key=>final?.[key])} best={result.kind==='training'?keys.map(key=>best?.[key]):undefined}/>
    })}
    {!hasMetrics&&<p className="rounded-md border border-dashed border-gray-700 p-4 text-sm text-gray-400">Detailed epoch metrics unavailable for this retained run.</p>}
    <p className="text-sm leading-6 text-gray-400">{AP_DEFINITION} The best checkpoint is the framework-selected checkpoint, not a separately optimized maximum for each metric. These training validation scores do not establish independent test performance.</p>
    {result.kind==='training'&&(authority?.linked_evaluations_version===1&&authority.project_scope===result.project_scope?
      <LinkedHeldOutEvaluations key={'linked:'+result.run_id+':'+result.output_sha256} result={result} authority={authority} onEvaluate={()=>changeTab('evaluation')}/>:
      <TrainerClassValidation key={'classes:'+result.run_id+':'+result.output_sha256} result={result} onEvaluate={()=>changeTab('evaluation')}/> )}

    {result.kind==='historical_training'&&<p className="text-sm text-amber-200">Historical run. Its checkpoint retains its original opaque role; best and last identities are not inferred.</p>}
    {result.workspace_state && <p className="text-sm text-amber-200">{result.workspace_state==='reclaimed'?'Workspace data reclaimed. Retained verified records are shown.':'Workspace cleanup was interrupted. Checkpoint operations may be unavailable.'}</p>}
    <div className="flex flex-wrap gap-2">
      {result.epochs?.length ? <button type="button" className="btn-primary" onClick={()=>changeTab('trends')}>Inspect training trends</button>:null}
      {result.kind==='training'&&!result.workspace_state&&<button type="button" className="btn-secondary" onClick={()=>changeTab('evaluation')}>Evaluate checkpoint</button>}
      <button type="button" className="btn-secondary" onClick={()=>changeTab('checkpoints')}>Inspect checkpoints</button>
    </div>
    <p className="text-xs text-gray-400">Training completion does not register, promote or activate a model for annotation.</p>
  </div>
}

function EvaluationConfiguration({result,deviceLabels}:{
  result:Extract<TrainerResults,{kind:'evaluation'}>;deviceLabels:{id:string;label:string}[]
}){
  const {evaluation,provenance,metrics}=result
  const {settings}=evaluation
  return <section className="space-y-3" aria-label="Evaluation configuration">
    <h3 className="text-lg font-semibold">Evaluation configuration</h3>
    <ValueGrid values={[
      ['Dataset',evaluation.dataset==='independent_test'?'Held-out test set':'Training validation set'],
      ['Images evaluated',metrics.images],['Checkpoint',evaluation.intake_id?'Imported SafeTensors':evaluation.checkpoint_role==='best'?'Best':'Last'],
      ...evaluationSettingFields.map(([key,label]):[string,React.ReactNode]=>[
        key==='seed'?'Evaluation seed':label,number(settings[key]/(key.endsWith('_ppm')?1e6:1))]),
      ['Precision',settings.precision.toUpperCase()],
      ['Separate pixel threshold',settings.pixel_confidence_ppm===undefined?'None':settings.pixel_confidence_ppm/1e6],
    ]}/>
    <ValueGrid values={[
      ['Device',labelDevice(provenance.device,deviceLabels)],['Execution profile',labelProfile(provenance.execution_profile)],
      ['Platform',provenance.platform??'Unavailable'],['Framework version',provenance.framework_version??'Unavailable'],
      ['PyTorch version',provenance.torch_version??'Unavailable'],
    ]}/>
    {settings.shape_metrics&&<section aria-label="Shape metric configuration" className="space-y-2 rounded-md border border-gray-700 p-3">
      <h4 className="font-medium">Shape metric configuration</h4>
      <dl className="grid gap-3 sm:grid-cols-2 text-sm">
        <div><dt className="text-xs text-gray-400">Boundary tolerance (pixels)</dt><dd>{settings.shape_metrics.boundary_tolerance_pixels}</dd></div>
        <div><dt className="text-xs text-gray-400">clDice classes</dt><dd className="break-words">{settings.shape_metrics.cldice_labels.join(', ')||'None'}</dd></div>
      </dl>
    </section>}
    {provenance.cpu_policy&&<p className="text-sm">CPU limit {provenance.cpu_policy.max_logical_cpus} logical CPUs · {provenance.cpu_policy.framework_threads} framework thread</p>}
    {evaluation.intake_id ? <p className="break-all">Imported weights {evaluation.intake_id}</p> : <p className="text-sm text-gray-400">Source training: <Link className="text-blue-300 underline" to={`/trainer?view=results&run=${evaluation.source_run_id}&section=configuration`}>View source run configuration</Link></p>}
  </section>
}

function Configuration({result,deviceLabels}: {result:TrainerResults;deviceLabels:{id:string;label:string}[]}) {
  const provenance=result.provenance
  const config = provenance.training_config
  const isEvaluation=result.kind==='evaluation'
  const training=<section className="space-y-3">
      <h3 className="text-lg font-semibold">Dataset and training configuration</h3>
      <ValueGrid values={[
        ['Epochs',config.epochs],['Batch size',config.batch_size],['Seed',config.training_seed],
        ['Training images',provenance.split_plan.train_member_ids.length],['Validation images',provenance.split_plan.validation_member_ids.length],
        ...(!isEvaluation?[['Device',labelDevice(provenance.device,deviceLabels)] as [string,React.ReactNode]]:[]),
      ]}/>
      <dl className="grid gap-3 sm:grid-cols-2 text-sm">
        {([
          ['Model',`${provenance.model_identity.model_family}${provenance.model_identity.model_scale}`],
          ['Task',taskName(provenance.model_identity.architecture_head)],
          ...(!isEvaluation?[['Execution profile',labelProfile(provenance.execution_profile)],
            ['Recipe profile',provenance.recipe_profile],['Platform',provenance.platform],
            ['Framework version',provenance.framework_version],['PyTorch version',provenance.torch_version]]:[]),
        ] as [string,string|undefined|null][]).map(([label,value])=><div className="min-w-0 rounded-md border border-gray-700 p-3" key={label}>
          <dt className="text-xs text-gray-400">{label}</dt><dd className="mt-1 break-all">{value??'Unavailable'}</dd>
        </div>)}
      </dl>
      {!isEvaluation&&provenance.cpu_policy && <p className="text-sm">CPU limit {provenance.cpu_policy.max_logical_cpus} logical CPUs · {provenance.cpu_policy.framework_threads} framework thread</p>}
      {provenance.research_settings && <section className="rounded-md border border-gray-700 p-3">
        <h4 className="font-medium">Accepted research settings</h4>
        <p className="mt-1 text-xs text-gray-400">Values are preserved in the recorded configuration units (ppm fields use a scale of 1,000,000).</p>
        <dl className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {Object.entries(provenance.research_settings).map(([name,value])=><div key={name} className="min-w-0 rounded-md bg-gray-900/50 p-2 text-sm">
            <dt className="break-words text-xs text-gray-400">{name}</dt><dd className="break-all tabular-nums">{String(value)}</dd>
          </div>)}
        </dl>
      </section>}
      {result.kind==='training'&&result.effective_training_settings&&<section className="rounded-md border border-gray-700 p-3">
        <h4 className="font-medium">Effective framework settings</h4>
        <dl className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {Object.entries(result.effective_training_settings).map(([name,value])=><div key={name} className="min-w-0 rounded-md bg-gray-900/50 p-2 text-sm">
            <dt className="break-words text-xs text-gray-400">{name}</dt><dd className="break-all">{value}</dd>
          </div>)}
        </dl>
      </section>}
      {provenance.initialization?.kind==='registered_parent'&&<p className="text-sm">Initialized from the {provenance.initialization.role} checkpoint of{' '}
        <Link className="text-blue-300 underline" to={`/model-lake?version=${provenance.initialization.version_id}`}>the registered parent</Link>.
        {provenance.parent_checkpoint&&<> {provenance.parent_checkpoint.parameters_changed} of {provenance.parent_checkpoint.parameters_verified} parameter tensors changed during training.</>}
      </p>}
      {provenance.initialization?.kind==='imported_safetensors'&&<div className="break-all text-sm">
        <p>Imported SafeTensors · SHA-256 {provenance.initialization.checkpoint_sha256}</p>
        <p>Upstream training data unknown. Parameter changes alone cannot establish improvement.</p>
        {provenance.parent_checkpoint&&<p>{provenance.parent_checkpoint.parameters_changed} of {provenance.parent_checkpoint.parameters_verified} parameter tensors changed.</p>}
        {provenance.parent_checkpoint?.first_step&&<p>First step · {provenance.parent_checkpoint.first_step.optimizer} · {provenance.parent_checkpoint.first_step.frozen} frozen · {provenance.parent_checkpoint.first_step.groups.map(g=>g.parameters+' parameters at LR '+g.lr+' with decay '+g.weight_decay).join(' · ')}</p>}
      </div>}
      {provenance.initialization?.kind==='resume_training'&&<p className="text-sm">Stateful continuation from <Link className="text-blue-300 underline" to={`/trainer?view=${provenance.initialization.source_recovery_sha256?'runs':'results'}&run=${provenance.initialization.source_run_id}`}>source phase</Link> at cumulative epoch {provenance.initialization.source_epoch}. {provenance.initialization.dataset_expansion?`${provenance.initialization.dataset_expansion.added_train_count} new training images; holdout preserved.`:'Original sealed dataset.'}</p>}
      {result.kind==='training'&&result.optimizer_steps!=null&&<p className="text-sm">Optimizer steps: {number(result.optimizer_steps)}</p>}
    </section>
  return <div className="space-y-4 min-w-0">
    {result.kind==='evaluation'?<>
      <EvaluationConfiguration result={result} deviceLabels={deviceLabels}/>
      <details className="rounded-md border border-gray-700 p-3">
        <summary className="cursor-pointer font-medium">Source training configuration</summary>
        <div className="mt-3 space-y-3">
          <p className="text-xs text-gray-400">Retained training plan. For source training hardware and effective settings, open the source run above.</p>
          {training}
        </div>
      </details>
    </>:training}
    <details className="rounded-md border border-gray-700 p-3">
      <summary className="cursor-pointer font-medium">Provenance and immutable identities</summary>
      <dl className="mt-3 grid gap-2 text-sm">
        {([
          ['Run ID',result.run_id],['Output SHA-256',result.output_sha256],['Plan',provenance.plan_id],
          ['Plan digest',provenance.plan_digest],['Snapshot',provenance.snapshot_id],['Publication',provenance.publication_id],
          ['Manifest SHA-256',provenance.manifest_sha256],['Execution request SHA-256',provenance.request_sha256],
          ['Initial checkpoint SHA-256',provenance.initial_checkpoint?.sha256],
          ['Device identity',provenance.device],['Execution profile identity',provenance.execution_profile],
          ['Recipe profile identity',provenance.recipe_profile],
          ['Evaluation checkpoint SHA-256',result.kind==='evaluation'?result.evaluation.checkpoint_sha256:undefined],
          ['Held-out snapshot',result.kind==='evaluation'?result.evaluation.selection?.snapshot_id:undefined],
        ] as [string,string|undefined][]).filter(([,value])=>value!=null).map(([label,value])=><div key={label}>
          <dt className="text-xs text-gray-400">{label}</dt><dd className="break-all font-mono text-xs">{value}</dd>
        </div>)}
        {provenance.software&&Object.entries(provenance.software).map(([name,value])=><div key={name}>
          <dt className="text-xs text-gray-400">{name.replace(/_/g,' ')}</dt><dd className="break-all">{value??'Unavailable'}</dd>
        </div>)}
      </dl>
      <p className="mt-3 text-xs text-gray-400">Export JSON for the complete retained plan, configuration, dataset membership and evidence identifiers.</p>
    </details>
    <ArtifactInventory result={result}/>
  </div>
}

function ArtifactInventory({result}: {result:TrainerResults}) {
  return <details className="rounded-md border border-gray-700 p-3">
    <summary className="cursor-pointer font-medium">Artifact inventory</summary>
    {!result.artifacts.length ? <p className="mt-2 text-sm text-gray-400">No separately listed artifacts.</p> :
      <ul className="mt-3 space-y-2">{result.artifacts.map(item=><li key={item.role} className="rounded-md bg-gray-900/40 p-2 text-sm">
        <div className="flex flex-wrap justify-between gap-2"><span>{item.role}</span><span className="text-gray-400">{bytes(item.bytes)}{item.availability==='reclaimed'?' · Reclaimed':''}</span></div>
        <code className="mt-1 block break-all text-xs text-gray-400">{item.sha256}</code>
      </li>)}</ul>}
  </details>
}

function Checkpoints({result,scope,annotationRole}: {result:Exclude<TrainerResults,{kind:'evaluation'}>;scope:string;annotationRole?:'best'|'last'}) {
  const [registered,setRegistered]=useState<Partial<Record<'best'|'last',string>>>({})
  const [registering,setRegistering]=useState<'best'|'last'|null>(null)
  const [modelName,setModelName]=useState('')
  const [modelDescription,setModelDescription]=useState('')
  const [error,setError]=useState('')
  async function register(role:'best'|'last') {
    setRegistering(role)
    setError('')
    try {
      const capability=await api.getTrainerCapabilities()
      if(capability.project_scope!==scope)throw new Error('Project changed.')
      const version=await api.updateModelLake<{id:string}>(capability,'/versions',{
        run_id:result.run_id,role,name:modelName.trim(),description:modelDescription.trim(),
      })
      if(!/^[a-f0-9]{64}$/.test(version.id))throw new Error('Registration identity could not be verified.')
      forgetTrainerCache(scope)
      setRegistered(previous=>({...previous,[role]:version.id}))
    }catch(issue){setError(modelLakeError(issue))}
    finally{setRegistering(null)}
  }
  return <div className="space-y-4">
    <div>
      <h3 className="text-lg font-semibold">{annotationRole?'Register checkpoint for annotation':'Checkpoints'}</h3>
      <p className="mt-1 text-sm text-gray-400">{annotationRole?'Register the selected checkpoint, then open its annotation controls. Registration does not load, select or promote the model.':'Verified retained identities. Registration in Model Lake is explicit and does not activate or promote the model.'}</p>
    </div>
    {result.kind==='historical_training'?<>
      <p className="text-sm text-amber-200">Historical checkpoint role is opaque. Best/last roles are unavailable.</p>
      <ArtifactInventory result={result}/>
    </>:<>
      {result.selection&&<p className="text-xs text-gray-400">Framework checkpoint selection: {result.selection.fitness.join(' + ')} · ties: {result.selection.ties}.</p>}
      <details className="rounded-md border border-gray-700 p-3">
        <summary className="cursor-pointer font-medium">Model Lake display details</summary>
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          <label>Display name <input className="input w-full" value={modelName} maxLength={120} onChange={event=>setModelName(event.target.value)}/></label>
          <label>Description <textarea className="input w-full" value={modelDescription} maxLength={2000} onChange={event=>setModelDescription(event.target.value)}/></label>
        </div>
      </details>
      <div className="grid min-w-0 gap-3 lg:grid-cols-2">
        {(annotationRole?[annotationRole]:['best','last'] as const).map(role=>{
          const checkpoint=result.checkpoints[role]
          return <article key={role} className="min-w-0 rounded-lg border border-gray-700 bg-gray-900/35 p-4">
            <h4 className="font-semibold">{role==='best'?'Best checkpoint':'Last checkpoint'}</h4>
            <p className="mt-1 text-xs text-gray-400">{role==='best'?'Selected by framework fitness.':'Final saved checkpoint.'}</p>
            {checkpoint?<><dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
              <div><dt className="text-xs text-gray-400">Epoch</dt><dd className="mt-1 font-semibold">{number(checkpoint.epoch==null?undefined:checkpoint.epoch+(result.kind==='training'?result.continuation?.source_epoch??0:0))}</dd></div>
              <div><dt className="text-xs text-gray-400">Size</dt><dd className="mt-1 font-semibold">{bytes(checkpoint.bytes)}</dd></div>
            </dl>
            <details className="mt-3 text-sm"><summary>SHA-256</summary><code className="mt-1 block break-all text-xs">{checkpoint.sha256}</code></details>
            <div className="mt-4">
              {registered[role] && <Link className="btn-secondary mr-2 mb-2" to="/annotate"
                state={{annotationModel: scope + ':' + registered[role]}}>Open in Annotator</Link>}
              {checkpoint.availability==='reclaimed'||result.workspace_state?
                <p className="text-sm text-amber-200">{checkpoint.availability==='reclaimed'?'Workspace copy reclaimed.':'Workspace operation unavailable.'}</p>:
                registered[role]?<Link className="btn-primary" to={`/trainer?view=models&version=${registered[role]}${annotationRole?'&annotation=1':''}`}>{annotationRole?'Continue to annotation controls':`Open ${role} in Model Lake`}</Link>:
                <button type="button" className="btn-secondary min-h-11" disabled={registering!==null}
                  onClick={()=>void register(role)}>{registering===role?'Registering…':`Register ${role}`}</button>}
            </div></>:<p className="mt-3 text-sm text-gray-400">Unavailable</p>}
          </article>
        })}
      </div>
      {error&&<p role="alert" className="text-sm text-amber-200">{error}</p>}
      <ArtifactInventory result={result}/>
    </>}
  </div>
}

function ResultWorkspace({scope,run,result,follow,experimentName,description,fresh,checking,verificationError,retryVerification,authority}: LoadedResult & {
  follow:(id:string)=>void; experimentName?:string; description?:string;authority:TrainerContext|null
  fresh:boolean;checking:boolean;verificationError:string;retryVerification:()=>void
}) {
  const [query,setQuery]=useSearchParams()
  const location=useLocation()
  const title=result.kind==='evaluation'?'Evaluation results':'Training results'
  const tabs: [ResultTab,string][] = result.kind==='evaluation'?
    [['overview','Overview'],['evaluation','Evaluation'],['configuration','Configuration']]:
    [['overview','Overview'],['trends','Training trends'],...(result.kind==='training'?[['evaluation','Evaluation'] as [ResultTab,string]]:[]),
      ['checkpoints','Checkpoints'],['configuration','Configuration']]
  const tab=tabs.find(([id])=>id===query.get('section'))?.[0]??'overview'
  const [evaluationVisited,setEvaluationVisited]=useState(tab==='evaluation')
  const [checkpointsVisited,setCheckpointsVisited]=useState(tab==='checkpoints')
  const [error,setError]=useState('')
  const [peers,setPeers]=useState<TrainerRun[]>([])
  const heading=useRef<HTMLHeadingElement>(null)
  useEffect(()=>{heading.current?.focus({preventScroll:true})},[])
  useEffect(()=>{if(tab==='evaluation')setEvaluationVisited(true);if(tab==='checkpoints')setCheckpointsVisited(true)},[tab])
  useEffect(()=>{
    if(result.kind!=='evaluation'||!evaluationVisited||!fresh)return
    const request=new AbortController()
    api.getTrainerRuns(scope,null,request.signal).then(page=>{
      if(!request.signal.aborted)setPeers(page.items)
    }).catch(()=>{if(!request.signal.aborted)setError('Comparable run history could not be loaded.')})
    return()=>request.abort()
  },[scope,result.kind,evaluationVisited,fresh])
  function changeTab(next:ResultTab) {
    const updated=new URLSearchParams(query)
    updated.set('section',next)
    setQuery(updated,{replace:true,state:location.state})
  }
  const seed = location.state?.trainerResultSeed as ResultEvaluationSeed|undefined
  const initialTest = query.get('dataset')==='independent_test'
  const boundSeed=initialTest&&seed?.scope===scope&&seed.runId===run.run_id?seed:undefined
  const model=result.provenance.model_identity
  const deviceLabels=useRecordedDeviceLabels(authority,result.provenance.device)
  function panelProps(id:ResultTab){return {role:'tabpanel',id:`result-panel-${id}`,'aria-labelledby':`result-tab-${id}`,tabIndex:0}}
  return <section className="min-w-0 space-y-4" aria-label="Training results workspace">
    <header className="panel min-w-0 p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 basis-64">
          <p className="text-xs font-medium text-blue-300">{title}</p>
          <h2 ref={heading} tabIndex={-1} className="mt-1 break-words text-2xl font-semibold text-gray-100 outline-none">{experimentName||`${model.model_family}${model.model_scale} · ${taskName(model.architecture_head)}`}</h2>
          {description&&<p className="mt-2 whitespace-pre-wrap break-words text-sm text-gray-300">{description}</p>}
          <p className="mt-2 text-sm text-gray-400">{experimentName&&`${model.model_family.toUpperCase()}${model.model_scale} · ${taskName(model.architecture_head)} · `}{labelProfile(result.provenance.execution_profile)} · {labelDevice(result.provenance.device,deviceLabels)}</p>
          <p className="mt-1 text-xs text-gray-400">Run <code title={run.run_id}>{run.run_id.slice(0,12)}</code> · {new Date(run.finished_at??run.created_at).toLocaleString()}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          {result.kind==='training'&&result.resume_state&&!result.resume_state.availability&&!result.workspace_state&&result.resume_state.epoch<500&&<Link className="btn-secondary" to={`/trainer?view=new&resume=${run.run_id}`}>Resume training</Link>}
          <button type="button" className="btn-secondary" disabled={!fresh} onClick={async()=>{
            try{
              const verified=await api.getTrainerResults(scope,run.run_id)
              if(verified.verification!=='verified'||verified.output_sha256!==result.output_sha256||verified.project_scope!==scope||verified.run_id!==run.run_id)
                throw new Error('Result identity changed.')
              download(`trainer-${run.run_id}.json`,new Blob([JSON.stringify(verified,null,2)],{type:'application/json'}))
            }catch{setError('JSON export could not be verified.')}
          }}>Export JSON</button>
          <button type="button" className="btn-secondary" disabled={!fresh} onClick={async()=>{
            try{download(`trainer-${run.run_id}.csv`,await api.getTrainerResultCsv(scope,run.run_id))}
            catch{setError('CSV export could not be verified.')}
          }}>Export CSV</button>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <p role="status" className={`inline-flex rounded-full border px-2.5 py-1 text-xs font-medium ${fresh?'border-emerald-700/60 bg-emerald-950/30 text-emerald-200':'border-gray-600 text-gray-300'}`}>
          {fresh?'Stored artifacts verified':checking?'Recorded results · verifying retained artifacts…':'Recorded results · not freshly verified'}</p>
        {!fresh&&!checking&&<button type="button" className="text-xs text-blue-300 underline" onClick={retryVerification}>Verify again</button>}
        {result.workspace_state&&<span className="rounded-full border border-amber-700/60 px-2.5 py-1 text-xs text-amber-200">Workspace {result.workspace_state}</span>}
        {result.artifact_cleanup_state&&<span className="rounded-full border border-gray-700 px-2.5 py-1 text-xs text-gray-300">{result.artifact_cleanup_state==='cleared'?'Artifacts cleared':'Artifact cleanup interrupted'}</span>}
      </div>
    </header>
    <div className="flex min-w-0 flex-wrap gap-1 rounded-md border border-gray-700 bg-gray-800/70 p-1" role="tablist" aria-label="Training result sections">
      {tabs.map(([id,label],index)=><button key={id} type="button" role="tab" id={`result-tab-${id}`} aria-selected={tab===id}
        aria-controls={`result-panel-${id}`} tabIndex={tab===id?0:-1}
        className={`min-h-11 rounded-md px-3 text-sm font-medium focus-visible:ring-2 focus-visible:ring-blue-400 ${tab===id?'bg-blue-600 text-white':'text-gray-300 hover:bg-gray-700 hover:text-white'}`}
        onClick={()=>changeTab(id)} onKeyDown={event=>{
          let next=index
          if(event.key==='ArrowRight')next=(index+1)%tabs.length
          else if(event.key==='ArrowLeft')next=(index+tabs.length-1)%tabs.length
          else if(event.key==='Home')next=0
          else if(event.key==='End')next=tabs.length-1
          else return
          event.preventDefault()
          changeTab(tabs[next][0])
          event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus()
        }}>{label}</button>)}
    </div>
    {(error||verificationError)&&<p role="alert" className="text-sm text-amber-200">{verificationError||error}</p>}
    {tab==='overview'&&<div {...panelProps('overview')}><Overview result={result} run={run} changeTab={changeTab} authority={authority}/></div>}
    {tab==='trends'&&result.kind!=='evaluation'&&<div {...panelProps('trends')}>
      {result.kind==='training'&&result.continuation&&authority?<TrainerCumulativeHistory result={result} authority={authority}/>:<TrainerTrainingTrends rows={result.epochs??[]} bestEpoch={result.kind==='training'?result.checkpoints.best?.epoch:undefined} epochOffset={result.kind==='training'?result.continuation?.source_epoch??0:0}/>}
      {result.final&&<details className="mt-3 rounded-md border border-gray-700 p-3">
        <summary className="cursor-pointer font-medium">Final and best checkpoint epoch metrics</summary>
        <div className="mt-2 overflow-x-auto"><MetricTable rows={[{label:'Final epoch',metrics:result.final},
          ...(result.kind==='training'?[{label:'Best checkpoint epoch',metrics:result.best}]:[])]}/></div>
      </details>}
    </div>}
    {(tab==='evaluation'||evaluationVisited)&&result.kind!=='historical_training'&&
      <div {...panelProps('evaluation')} hidden={tab!=='evaluation'} className={result.kind==='evaluation'&&fresh?'min-w-0 space-y-4':'panel min-w-0 space-y-4 p-4'}>
        {!fresh?<p className="text-sm text-gray-300">Full artifact verification is required before evaluation or evidence attachment.</p>:result.kind==='training'?<>
          <p className="text-sm text-gray-400">Training validation records epoch metrics, including per-class scores when retained. Run an explicit checkpoint evaluation for separate verified class metrics, confidence and precision-recall curves, confusion matrices and supported mask evidence.</p>
          {result.workspace_state?<p>{result.workspace_state==='reclaimed'?'Workspace data reclaimed.':'Workspace cleanup was interrupted.'} Registered models can be evaluated from Model Lake.</p>:
            <EvaluationForm result={result} scope={scope} follow={follow} initialDataset={initialTest?'independent_test':undefined}
              initialSnapshot={boundSeed?.snapshot} initialSettings={boundSeed?.settings} initialTask={boundSeed?.task}
              initialRole={query.get('checkpoint')==='last'?'last':query.get('checkpoint')==='best'?'best':undefined}/>}
        </>:<>
          <EvaluationDetails result={result} scope={scope} peers={peers}/>
          <div className="flex justify-end border-t border-gray-700 pt-3">
            <Link className="btn-secondary" to={result.evaluation.intake_id ? `/model-lake?intake=${result.evaluation.intake_id}&evaluation=${run.run_id}` : `/model-lake?evaluation=${run.run_id}`}>Attach in Model Lake</Link>
          </div>
        </>}
      </div>}
    {(tab==='checkpoints'||checkpointsVisited)&&result.kind!=='evaluation'&&
      <div {...panelProps('checkpoints')} hidden={tab!=='checkpoints'}>{fresh?
        <Checkpoints result={result} scope={scope} annotationRole={query.get('annotation')==='1'?(query.get('checkpoint')==='last'?'last':query.get('checkpoint')==='best'?'best':undefined):undefined}/>:
        <section className="panel p-4"><p className="text-sm text-gray-300">Full artifact verification is required before checkpoint registration.</p><ArtifactInventory result={result}/></section>}</div>}
    {tab==='configuration'&&<div {...panelProps('configuration')}><Configuration result={result} deviceLabels={deviceLabels}/></div>}
  </section>
}

export default function TrainerRunResults({id,follow}: {id:string|null;follow:(id:string)=>void}) {
  const [loaded,setLoaded]=useState<LoadedResult|null>(null)
  const [error,setError]=useState('')
  const [retry,setRetry]=useState(0)
  const path=useStore(store=>store.datasetPath)
  const [metadata,setMetadata]=useState<{experiment_name?:string;experiment_description?:string}|null>(null)
  const [fresh,setFresh]=useState(false)
  const [authority,setAuthority]=useState<TrainerContext|null>(null)
  const [checking,setChecking]=useState(true)
  useEffect(()=>{
    const request=new AbortController()
    setFresh(false);setChecking(true)
    setError('')
    async function read(){
      if(!id||!(/^[0-9a-f]{32}$/).test(id)){setError('A valid training run must be selected.');return}
      try{
        let context
        try{context=await api.getTrainerContext(request.signal,false)}
        catch(issue){if(!unsupportedTrainerRead(issue))throw issue}
        if(request.signal.aborted)return
        if(context?.history_version===1){
          const scope=context.project_scope
          bindTrainerCache(path,scope,context.control_token)
          setAuthority(context)
          const generation=trainerGeneration()
          const key='result-view:'+id
          const cached=peekTrainerDisplay<{loaded:LoadedResult;metadata:{experiment_name?:string;experiment_description?:string}|null}>(scope,key)
          if(cached){setLoaded(cached.loaded);setMetadata(cached.metadata)}
          else {setLoaded(null);setMetadata(null)}
          const summary=await readTrainerDisplay(scope,key+':summary',request.signal,
            signal=>api.getTrainerResultView(context!,id,false,signal))
          if(request.signal.aborted||generation!==trainerGeneration())return
          if(summary.result){
            setLoaded({scope,run:summary.run,result:summary.result})
            setMetadata(summary.metadata)
          }
          const verified=await readTrainerDisplay(scope,key+':full',request.signal,
            signal=>api.getTrainerResultView(context!,id,true,signal))
          if(request.signal.aborted||generation!==trainerGeneration()||!verified.result)return
          const value={scope,run:verified.run,result:verified.result}
          setLoaded(value);setMetadata(verified.metadata);setFresh(true)
          saveTrainerDisplay(scope,key,{loaded:value,metadata:verified.metadata},generation)
          return
        }
        setLoaded(null);setMetadata(null);setAuthority(null)
        const scope=await api.getTrainerProject(request.signal)
        const run=await api.getTrainerRun(scope,id,request.signal)
        if(request.signal.aborted)return
        if(run.run_id!==id||run.execution_kind!=='ultralytics_train_v1'||run.state!=='SUCCEEDED'||run.result?.kind!=='ultralytics_train_v1'){
          setError('Verified results require a successfully completed training or evaluation run.')
          return
        }
        const result=await api.getTrainerResults(scope,id,request.signal)
        if(request.signal.aborted)return
        if(result.run_id!==id||result.project_scope!==scope||result.verification!=='verified'||
            result.output_sha256!==run.result.output_sha256||
            !matchesEvaluationSource(run,result)){
          setError('The retained result does not match the selected project and run.')
          return
        }
        setLoaded({scope,run,result});setFresh(true)
        if(run.submission_id){
          // The associated receipt supplies display metadata only. Results remain
          // bound to verified run/output identities even if the receipt is unavailable.
          try{
            const capability=await api.getTrainerContext(request.signal)
            if(request.signal.aborted||capability.project_scope!==scope)return
            const item=await api.getTrainerSubmission(capability,run.submission_id,false,request.signal)
            if(!request.signal.aborted&&item.scope_id===scope&&item.run_id===id&&item.submission_id===run.submission_id)
              setMetadata({experiment_name:item.experiment_name??undefined,experiment_description:item.experiment_description??undefined})
          }catch{/* Keep the verified model/run heading. */}
        }
      }catch(issue){
        if(!request.signal.aborted){
          setFresh(false)
          if(axios.isAxiosError(issue)&&[404,409].includes(issue.response?.status??0)){
            forgetTrainerCache()
            setLoaded(null);setMetadata(null)
          }
          setError('Verified results are unavailable. The run may be missing, or its retained artifacts could not be verified.')
        }
      }finally{if(!request.signal.aborted)setChecking(false)}
    }
    void read()
    return()=>request.abort()
  },[id,retry,path])
  if(!loaded)return <section aria-label="Training results workspace" className="panel space-y-3 p-5">
    <h2 className="text-lg font-semibold">Training results</h2>
    <p role={error?'alert':'status'}>{error||'Verifying stored results…'}</p>
    {error&&<div className="flex flex-wrap gap-2">
      <button type="button" className="btn-secondary" onClick={()=>setRetry(value=>value+1)}>Retry results</button>
      {id&&/^[0-9a-f]{32}$/.test(id)&&<Link className="btn-secondary" to={`/trainer?view=runs&run=${id}`}>Open run progress</Link>}
    </div>}
  </section>
  return <ResultWorkspace key={loaded.scope+':'+loaded.run.run_id+':'+loaded.result.output_sha256} {...loaded} follow={follow} experimentName={metadata?.experiment_name} description={metadata?.experiment_description}
    fresh={fresh} checking={checking} verificationError={error} authority={authority} retryVerification={()=>setRetry(value=>value+1)}/>
}
