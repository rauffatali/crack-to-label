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

export function EvaluationNumericFields({settings,onChange,disabled=false,segmentation=false}:{
  settings:TrainerEvaluationConfig;onChange:(settings:TrainerEvaluationConfig)=>void;disabled?:boolean;segmentation?:boolean
}){
  return <>{evaluationSettingFields.map(([key,label,min,max,step])=>{
    const scale=key.endsWith('_ppm')?1e6:1
    return <label key={key}>{label}<input className="input block w-full" type="number" required min={min} max={max} step={step}
      disabled={disabled} value={Number.isFinite(settings[key])?settings[key]/scale:''}
      onChange={event=>onChange({...settings,[key]:Math.round(event.target.valueAsNumber*scale)})}/></label>
  })}
  {segmentation && <fieldset className="col-span-full space-y-2 text-sm">
    <legend className="font-medium">Pixel and shape metrics</legend>
    <p className="text-gray-300">Confidence above filters detections for AP ranking. Choose the operating threshold on validation data before testing.</p>
    <label className="flex items-center gap-2"><input type="checkbox" disabled={disabled}
      checked={settings.pixel_confidence_ppm!==undefined}
      onChange={event=>{
        const next={...settings}
        if(event.target.checked)next.pixel_confidence_ppm=settings.confidence_ppm
        else delete next.pixel_confidence_ppm
        onChange(next)
      }}/>Use a separate operating threshold</label>
    {settings.pixel_confidence_ppm!==undefined && <label>Pixel confidence (0–1)
      <input className="input block w-full" type="number" disabled={disabled} min={.000001} max={1} step={.000001} required
        value={Number.isFinite(settings.pixel_confidence_ppm)?settings.pixel_confidence_ppm/1e6:''}
        onChange={event=>onChange({...settings,pixel_confidence_ppm:Math.round(event.target.valueAsNumber*1e6)})}/>
    </label>}
  </fieldset>}</>
}

export function EvaluationGeometryIssues({issues}:{issues:import('../../api/client').EvaluationGeometryIssue[]}){
  if(!issues.length)return null
  const independenceIssue = issues.some(issue => ['evaluation_dataset_overlap', 'evaluation_image_match_suspected', 'evaluation_independence_unverified'].includes(issue.code))
  const reason=(code:string)=>code==='ambiguous_training_geometry_representations'?
    'Boxes and polygons cannot be matched unambiguously to the same annotated instances.':
    code==='unsupported_preparation_geometry'?'Annotation geometry does not match the retained training policy.':
    code==='invalid_training_source_geometry'?'Annotation has invalid bounds, degenerate geometry or overlapping contour edges for the selected task.':
    code==='evaluation_dataset_overlap'?'Confirmed overlap with training or validation evidence.':
    code==='evaluation_image_match_suspected'?'Possible re-encoding of a training or validation image.':
    code==='evaluation_independence_unverified'?'Test independence could not be verified. Check the image and model lineage.':code.replace(/_/g,' ')
  return <section role="alert" className="space-y-2 rounded-md border border-amber-700 bg-amber-950/20 p-3 text-sm text-amber-200" aria-label="Held-out geometry issues">
    <h4 className="font-semibold">{independenceIssue ? 'Held-out test verification needs attention' : 'Held-out test geometry needs attention'}</h4>
    <p>{independenceIssue
      ? 'Check the retained training lineage or choose another independently sourced test snapshot.'
      : 'Correct or review the saved annotations and freeze a new test set.'}</p>
    <ul className="max-h-64 space-y-2 overflow-auto text-xs">{issues.map((issue,index)=><li key={issue.image+':'+index} className="break-all">
      <span className="font-medium">{issue.image ?? reason(issue.code)}</span>{(issue.detail || issue.image) && <p>{issue.detail??reason(issue.code)}</p>}<span className="text-gray-400">{issue.code}</span>
    </li>)}</ul>
  </section>
}
