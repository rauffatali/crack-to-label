import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { TrainerRefreshButton } from '../components/trainer/TrainerPresentation'
import { api, modelLakeError, type TrainerTestComparisonRow, type TrainerShapeMetric, type LakeInventory, type LakeVersion, type TrainerContext } from '../api/client'

export const formatScore = (value: number | null | undefined) => typeof value==='number'&&Number.isFinite(value)?value.toFixed(3):'—'
export function matchesTestCheckpoint(row:TrainerTestComparisonRow,runId:string,role:string|undefined,sha:string|undefined,outputSha?:string){
  return !!sha&&row.source_run_id===runId&&row.checkpoint_role===role&&row.checkpoint_sha256===sha&&
    (!outputSha||!row.source_output_sha256||row.source_output_sha256===outputSha)
}
export function newestTests(rows:TrainerTestComparisonRow[]){
  return [...rows].sort((a,b)=>Date.parse(b.created_at)-Date.parse(a.created_at)||a.evaluation_run_id.localeCompare(b.evaluation_run_id))
}
const names = { dice: 'Dice', iou: 'IoU', cldice: 'clDice', boundary_fscore: 'Boundary F',
  boundary_fscore_sensitivity: 'Boundary F (sensitivity)', assd_pixels: 'ASSD (px) ↓', hd95_pixels: 'HD95 (px) ↓' }
type ShapeKey = keyof typeof names
const SCORE_METRICS = [
  {label:'Precision',field:'precision',box:'boxPrecision',mask:'maskPrecision'},
  {label:'Recall',field:'recall',box:'boxRecall',mask:'maskRecall'},
  {label:'AP50',field:'map50',box:'box50',mask:'mask50'},
  {label:'AP',field:'map50_95',box:'box',mask:'mask'},
] as const

type SortKey = typeof SCORE_METRICS[number]['box'|'mask'] | 'val' | ShapeKey

export function scoreColumns(task:string){
  return SCORE_METRICS.flatMap(({label,field,box,mask})=>[
    {label,field,key:box,kind:'box' as const,subscript:'box'},
    ...(task==='instance_segmentation'?[{label,field,key:mask,kind:'mask' as const,subscript:'seg'}]:[]),
  ])
}

export function ScoreHeading({label,subscript}:{label:string;subscript:string}){
  return <>{label}<sub className="ml-0.5 text-[0.7em]">{subscript}</sub></>
}
const keys: ShapeKey[] = ['dice','iou','cldice','boundary_fscore','boundary_fscore_sensitivity','assd_pixels','hd95_pixels']

export function testMetric(row: TrainerTestComparisonRow, metric: SortKey, classId: number) {
  if (metric === 'box' || metric === 'mask') return row[metric]?.map50_95 ?? null
  if (metric === 'box50' || metric === 'mask50') return row[metric==='box50'?'box':'mask']?.map50 ?? null
  if (metric === 'boxRecall' || metric === 'maskRecall') return row[metric==='boxRecall'?'box':'mask']?.recall ?? null
  if (metric === 'boxPrecision' || metric === 'maskPrecision') return row[metric==='boxPrecision'?'box':'mask']?.precision ?? null
  if (metric === 'val') return (row.task === 'instance_segmentation' ? row.validation?.mask : row.validation?.box) ?? null
  const cls = row.classes.find(item => item.class_id === classId)
  if (metric === 'dice' || metric === 'iou') return cls?.foreground_positive[metric === 'dice' ? 'mean_dice' : 'mean_iou'] ?? null
  const reduction=cls?.shape?.[metric]
  if ((metric==='assd_pixels'||metric==='hd95_pixels') &&
      (!reduction?.image_count || reduction.defined_count!==reduction.image_count)) return null
  return reduction?.mean ?? null
}

function sameCheckpoint(row:TrainerTestComparisonRow,version:LakeVersion){
  return matchesTestCheckpoint(row,version.run_id,version.role,version.sha256,version.source_output_sha256??undefined)
}

function ModelLakeAction({ row, inventory, pending, disabled, change, error }: {
  row:TrainerTestComparisonRow;inventory:LakeInventory|null;pending:boolean;disabled:boolean;
  change:(row:TrainerTestComparisonRow,version?:LakeVersion)=>void;error:string
}) {
  const version=inventory?.versions.find(item=>sameCheckpoint(row,item))
  const conflict=!version&&inventory?.versions.some(item=>item.run_id===row.source_run_id&&item.role===row.checkpoint_role)
  const blocked=version&&(version.status!=='candidate'||inventory?.active===version.id||inventory?.baseline?.version_id===version.id
    ?'Protected model lifecycle or baseline.':inventory?.runtime.version_id===version.id||
      (inventory?.runtime.loading&&inventory.runtime.requested_version===version.id)?'Unload this model before unregistering.':'')
  const reason=conflict?'Registered checkpoint identity differs.':blocked||(!inventory?'Checking registration state…':'')
  return <div className="space-y-1">
    <div className="flex min-h-8 items-center whitespace-nowrap">
      <button type="button" className={version?'btn-danger min-h-8 text-xs':'btn min-h-8 bg-green-700 text-white hover:bg-green-600 active:bg-green-800 text-xs'}
        disabled={disabled||pending||!!reason} onClick={()=>change(row,version)}>
        {pending?'Verifying model…':version?'Unregister model':'Register model'}
      </button>
    </div>
    {reason&&<p className="max-w-48 text-xs text-gray-400">{reason}</p>}
    {error&&<p role="alert" className="max-w-56 text-xs text-amber-300">{error}</p>}
  </div>
}

export default function TrainerTestComparison({scope,authority,inventory,registryBusy,rows,group,onGroupChange,loaded,busy,unavailable,more,onRefresh,onRegistered,names:modelNames}: {
  scope:string;authority:TrainerContext;inventory:LakeInventory|null;registryBusy:boolean;rows:TrainerTestComparisonRow[];group:string;onGroupChange:(id:string)=>void
  loaded:boolean;busy:boolean;unavailable:number;more:boolean;onRefresh:()=>void;onRegistered:()=>Promise<void>;names:Map<string,string>
}) {
  const writing=useRef(false)
  const [pending,setPending]=useState('')
  const [registrationError,setRegistrationError]=useState<{id:string;text:string}|null>(null)
  async function changeRegistration(row:TrainerTestComparisonRow,version?:LakeVersion){
    if(writing.current||registryBusy||!inventory||inventory.scope!==scope||authority.project_scope!==scope)return
    if(version&&!window.confirm('Unregister this checkpoint? Training results, original weights and evaluation evidence will be preserved. This does not reject the model.'))return
    writing.current=true;setPending(row.evaluation_run_id);setRegistrationError(null)
    try {
      const current=await api.getModelLake(authority)
      if(current.scope!==scope||current.revision!==inventory.revision)throw new Error('The registry changed. Review the current registration before retrying.')
      const existing=current.versions.find(item=>item.run_id===row.source_run_id&&item.role===row.checkpoint_role)
      if(version){
        if(existing?.id!==version.id||!sameCheckpoint(row,existing))throw new Error('Registered checkpoint identity changed.')
        await api.updateModelLake(authority,`/versions/${version.id}/unregister`,{revision:current.revision})
      }else{
        if(existing)throw new Error('The checkpoint registration changed. Review the current registry.')
        // Registration verifies the retained source; evaluation attachment is a separate
        // idempotent operation tied to the verified registered checkpoint.
        const result=await api.updateModelLake<{id:string}>(authority,'/versions',
          {run_id:row.source_run_id,role:row.checkpoint_role,name:'',description:''})
        const updated=await api.getModelLake(authority)
        const entry=updated.versions.find(item=>item.id===result.id)
        if(updated.scope!==scope||!entry||!sameCheckpoint(row,entry))throw new Error('Registered checkpoint differs from the evaluated checkpoint.')
        await api.updateModelLake(authority,`/versions/${entry.id}/evidence`,
          {run_id:row.evaluation_run_id,revision:updated.revision})
      }
    }catch(issue){setRegistrationError({id:row.evaluation_run_id,text:modelLakeError(issue)})}
    finally{
      try{await onRegistered()}finally{writing.current=false;setPending('')}
    }
  }
  const [view,setView] = useState<'coco'|'shape'>('coco')
  const [classId,setClassId] = useState(0)
  const [sort,setSort] = useState<SortKey>('box')
  const [asc,setAsc] = useState(false)
  useEffect(()=>{setClassId(0);setSort('box');setAsc(false);setView('coco')},[group])
  const groups = useMemo(() => {
    const map = new Map<string,TrainerTestComparisonRow[]>()
    for (const row of rows) map.set(row.comparison_group,[...(map.get(row.comparison_group)??[]),row])
    return map
  },[rows])
  const active = groups.get(group) ?? []
  const sample = active[0]
  const columns=scoreColumns(sample?.task??'')
  const sorted=[...active].sort((a,b)=>{
    const x=testMetric(a,sort,classId), y=testMetric(b,sort,classId)
    if(x==null||y==null)return x==null?(y==null?0:1):-1
    return asc?x-y:y-x
  })
  function header(key:SortKey,title:string,subscript?:string){
    return <th key={key} scope="col" aria-sort={sort===key?(asc?'ascending':'descending'):undefined} className="px-2 py-2 whitespace-nowrap">
      <button className="hover:text-blue-300 text-left" aria-label={subscript?`${title} ${subscript}`:title} onClick={()=>{setAsc(sort===key?!asc:key==='assd_pixels'||key==='hd95_pixels');setSort(key)}}>
        {subscript?<ScoreHeading label={title} subscript={subscript}/>:title}{sort===key?(asc?' ↑':' ↓'):''}
      </button>
    </th>
  }
  return <section className="panel min-w-0 p-4 space-y-3" aria-label="Test performance comparison">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div><h3 className="font-semibold text-blue-300">Held-out test performance</h3>
      <p className="text-xs text-gray-400">Compare checkpoints on identical frozen inputs and settings, then choose a model for annotation.</p>
      {rows.some(row=>row.verification==='recorded')&&<p className="text-xs text-gray-400">Recorded test evidence · open results for full artifact verification.</p>}</div>
      <TrainerRefreshButton disabled={busy} onRefresh={onRefresh} label="Refresh test results"/>
    </div>
    {!loaded && <p className="text-sm text-gray-400">{busy?'Reading retained test results…':'Test results are unavailable. Refresh to try again.'}</p>}
    {loaded && !rows.length && <p className="text-sm text-gray-400">No verified held-out test results{more?' on the loaded history pages.':' yet. Use Evaluate on test set on a model above.'}</p>}
    {!!unavailable && <p role="status" className="text-xs text-amber-300">{unavailable} evaluation results could not be verified or matched to their checkpoint and are excluded.</p>}
    {sample&&<>
      <div className="flex flex-wrap items-end gap-3">
        <label className="min-w-0 max-w-full text-sm">Comparable test group<select className="input block max-w-full" value={group} onChange={event=>onGroupChange(event.target.value)}>
          {[...groups].map(([id,items])=><option value={id} key={id}>{items[0].images} images · {items[0].task.replace(/_/g,' ')} · {items[0].settings.image_size}px · {items.length} evaluations · {id.slice(0,8)}</option>)}
        </select></label>
        <div className="flex gap-1">
          <button className={view==='coco'?'btn-primary text-xs':'btn-secondary text-xs'} onClick={()=>{setView('coco');setSort('box');setAsc(false)}}>COCO-style AP</button>
          <button className={view==='shape'?'btn-primary text-xs':'btn-secondary text-xs'} disabled={!sample.classes.length} onClick={()=>{setView('shape');setSort('cldice');setAsc(false)}}>Mask quality</button>
        </div>
        {view==='shape'&&<label className="text-sm">Class<select className="input block" value={classId} onChange={event=>setClassId(Number(event.target.value))}>
          {sample.classes.map(cls=><option key={cls.class_id} value={cls.class_id}>{cls.label}</option>)}
        </select></label>}
        <button className="btn-ghost text-xs" onClick={()=>void navigator.clipboard.writeText(sample.snapshot_id)}>Copy test snapshot ID</button>
      </div>
      <p className="text-xs text-gray-400">Population {sample.population_digest.slice(0,12)} · AP confidence {sample.settings.confidence_ppm/1e6}{sample.settings.pixel_confidence_ppm!==undefined && ' · pixel confidence '+sample.settings.pixel_confidence_ppm/1e6} · NMS IoU {sample.settings.iou_ppm/1e6} · max detections {sample.settings.max_detections}.
        {sample.settings.shape_metrics&&` Boundary tolerances ${sample.settings.shape_metrics.boundary_tolerance_pixels} / ${2*sample.settings.shape_metrics.boundary_tolerance_pixels} px.`}</p>
      <div className="overflow-x-auto"><table className="w-full text-sm text-left">
        <thead className="bg-gray-800"><tr><th className="p-2">Training run / checkpoint</th>{header('val','Validation AP',sample.task==='instance_segmentation'?'seg':'box')}
          {view==='coco'?columns.map(column=>header(column.key,column.label,column.subscript)):keys.map(key=>header(key,names[key]))}
          <th scope="col" className="p-2 whitespace-nowrap">View evaluation</th>
          <th scope="col" className="p-2 whitespace-nowrap">Registration</th></tr></thead>
        <tbody>{sorted.map(row=><tr key={row.evaluation_run_id} className="border-t border-gray-700 align-top">
          <th scope="row" className="p-2 font-normal min-w-36"><span className="font-medium break-words">{modelNames.get(row.source_run_id)??`${row.model.model_family.toUpperCase()}${row.model.model_scale}`}</span><br/>
            <span className="text-xs text-gray-400">{row.checkpoint_role} · </span>
            <Link className="text-xs text-blue-300 underline" to={`/trainer?view=results&run=${row.source_run_id}`}>{row.source_run_id.slice(0,12)}</Link>
          </th>
          <td className="p-2 tabular-nums">{formatScore(testMetric(row,'val',classId))}</td>
          {view==='coco'?columns.map(column=>
            <td key={column.key} className="p-2 tabular-nums">{formatScore(testMetric(row,column.key,classId))}</td>):
            keys.map(key=><td key={key} className="p-2 tabular-nums">{formatScore(testMetric(row,key,classId))}
              {key!=='dice'&&key!=='iou'&&row.classes.find(cls=>cls.class_id===classId)?.shape?.[key as TrainerShapeMetric]&&
                <div className="text-xs text-gray-400">{row.classes.find(cls=>cls.class_id===classId)!.shape![key as TrainerShapeMetric].defined_count} of {row.classes.find(cls=>cls.class_id===classId)!.shape![key as TrainerShapeMetric].image_count} defined</div>}</td>)}
          <td className="p-2">
            <div className="flex min-h-8 items-center whitespace-nowrap"><Link aria-label="View evaluation" className="text-xs text-blue-300 underline underline-offset-2" to={`/trainer?view=results&run=${row.evaluation_run_id}`}>View</Link></div>
          </td>
          <td className="p-2">
            <ModelLakeAction row={row} inventory={inventory} pending={pending===row.evaluation_run_id} disabled={registryBusy||!!pending}
              change={(item,version)=>void changeRegistration(item,version)} error={registrationError?.id===row.evaluation_run_id?registrationError.text:''}/>
          </td>
        </tr>)}</tbody>
      </table></div>
      <p className="text-xs text-gray-400">AP denotes AP50–95 (IoU 0.50–0.95). AP50 and AP are retained metrics from the existing Ultralytics evaluator. Validation AP is for the primary task (box for detection, seg for instance segmentation). Mask metrics are foreground-positive class means; lower surface distances are better. Distances with missing foreground cases are excluded from ranking. Different runtimes may affect numerical results. Choosing a model using these results makes this a selection benchmark, not an untouched publication test.</p>
    </>}
    {more&&<p className="text-xs text-gray-400">Load more history in the model library to discover additional evaluations.</p>}
  </section>
}
