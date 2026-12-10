import type { TrainerEvaluationConfig } from '../../api/client'

export const defaultEvaluationSettings:TrainerEvaluationConfig={
  image_size:160,batch_size:2,confidence_ppm:1000,iou_ppm:700000,max_detections:300,seed:0,precision:'fp32',
}
export const evaluationSettingFields=[
  ['image_size','Image size (px)',96,320,32],
  ['batch_size','Batch size',1,2,1],
  ['confidence_ppm','Confidence (0–1)',.000001,1,.000001],
  ['iou_ppm','NMS IoU (0–1)',.000001,1,.000001],
  ['max_detections','Maximum detections per image',1,300,1],
  ['seed','Seed',0,4294967295,1],
] as const

export function EvaluationNumericFields({settings,onChange,disabled=false}:{
  settings:TrainerEvaluationConfig;onChange:(settings:TrainerEvaluationConfig)=>void;disabled?:boolean
}){
  return <>{evaluationSettingFields.map(([key,label,min,max,step])=>{
    const scale=key.endsWith('_ppm')?1e6:1
    return <label key={key}>{label}<input className="input block w-full" type="number" required min={min} max={max} step={step}
      disabled={disabled} value={Number.isFinite(settings[key])?settings[key]/scale:''}
      onChange={event=>onChange({...settings,[key]:Math.round(event.target.valueAsNumber*scale)})}/></label>
  })}</>
}

export function EvaluationGeometryIssues({issues}:{issues:import('../../api/client').EvaluationGeometryIssue[]}){
  if(!issues.length)return null
  const reason=(code:string)=>code==='ambiguous_training_geometry_representations'?
    'Boxes and polygons cannot be matched unambiguously to the same annotated instances.':
    code==='unsupported_preparation_geometry'?'Annotation geometry does not match the retained training policy.':
    code==='invalid_training_source_geometry'?'Annotation has invalid bounds, degenerate geometry or overlapping contour edges for the selected task.':
    code==='evaluation_dataset_overlap'?'Image belongs to the source training or validation set.':code.replace(/_/g,' ')
  return <section role="alert" className="space-y-2 rounded-md border border-amber-700 bg-amber-950/20 p-3 text-sm text-amber-200" aria-label="Held-out geometry issues">
    <h4 className="font-semibold">Held-out test geometry needs attention · {issues.length} image{issues.length===1?'':'s'}</h4>
    <p>Evaluation has not been submitted. Correct or review the saved annotations and freeze a new test set. No instances were dropped or automatically repaired.</p>
    <ul className="max-h-64 space-y-2 overflow-auto text-xs">{issues.map((issue,index)=><li key={issue.image+':'+index} className="break-all">
      <span className="font-medium">{issue.image}</span><p>{issue.detail??reason(issue.code)}</p><span className="text-gray-400">{issue.code}</span>
    </li>)}</ul>
  </section>
}
