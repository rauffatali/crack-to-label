import {useState} from 'react'
import type {TrainerResults,TrainerClassValidationRow} from '../../api/client'
import {metricValue} from './TrainerTrainingTrends'
import {AP_DEFINITION} from './trainerMetricLabels'

const fields = [['precision','Precision'],['recall','Recall'],['map50','AP50'],['map50_95','AP']] as const
type TrainingResult = Extract<TrainerResults,{kind:'training'}>
type Role = 'best'|'last'
type ClassRow=Omit<TrainerClassValidationRow,'label'>&{label?:string}

function ClassTable({title,rows,group,context}:{title:string;rows:ClassRow[];group:'box'|'mask';context:'validation'|'evaluation'}){
  return <div className="min-w-0 overflow-hidden rounded-md border border-gray-700">
    <div className="border-b border-gray-700 px-3 py-2 text-sm font-medium">{title}</div>
    <div className="max-h-96 overflow-auto">
      <table aria-label={title+' per-class '+context} className="w-full min-w-[460px] text-left text-sm">
        <thead className="sticky top-0 z-10 bg-gray-800 text-xs text-gray-300"><tr>
          <th scope="col" className="p-2.5">Class</th>
          <th scope="col" className="p-2.5 text-right">Instances</th>
          {fields.map(([key,label])=><th key={key} scope="col" className="p-2.5 text-right">{label}</th>)}
        </tr></thead>
        <tbody>{rows.map(row=><tr key={row.class_id} className="border-t border-gray-700">
          <th scope="row" className="max-w-48 break-words p-2.5 text-sm font-medium">{row.label??`Class ${row.class_id}`} <span className="text-xs font-normal text-gray-400 whitespace-nowrap">(ID {row.class_id})</span></th>
          <td className="p-2.5 text-right tabular-nums">{row.instances.toLocaleString()}</td>
          {row.instances===0||row[group]==null?<td colSpan={4} className="p-2.5 text-right text-xs text-gray-400">Unavailable</td>:
            fields.map(([key])=><td key={key} className="p-2.5 text-right tabular-nums">{metricValue(row[group]?.[key])}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
  </div>
}
export function TrainerClassMetrics({rows,segmentation,context='validation'}:{
  rows:ClassRow[];segmentation:boolean;context?:'validation'|'evaluation'
}){
  if(!rows.length)return <p className="text-sm text-gray-400">No per-class metrics retained.</p>
  return <>
    <div className={'grid min-w-0 gap-3 '+(segmentation?'xl:grid-cols-2':'')}>
      <ClassTable title="Bounding boxes" rows={rows} group="box" context={context}/>
      {segmentation&&<ClassTable title="Instance masks" rows={rows} group="mask" context={context}/>}
    </div>
    <p className="text-xs leading-5 text-gray-400">{AP_DEFINITION} Instances are ground-truth targets; zero-target classes have unavailable scores, not zero AP.</p>
  </>
}

export function hasRecordedClassValidation(result:TrainingResult){
  const evidence=result.class_validation
  return !!(evidence&&'checkpoints' in evidence&&Object.values(evidence.checkpoints).some(row=>row&&row.classes.length>0))
}

export default function TrainerClassValidation({result,onEvaluate}:{result:TrainingResult;onEvaluate:()=>void}){
  const evidence=result.class_validation
  const checkpoints=evidence&&'checkpoints' in evidence?evidence.checkpoints:null
  const [selection,setSelection]=useState<Role>('best')
  const role:Role=checkpoints?.[selection]?selection:checkpoints?.best?'best':'last'
  const current=checkpoints?.[role]
  const offset=result.continuation?.source_epoch??0
  const segmentation=result.provenance.model_identity.architecture_head==='instance_segment'
  return <section aria-label="Per-class training validation" className={current?"panel min-w-0 space-y-3 p-4":"min-w-0 rounded-md border border-gray-700 bg-gray-900/35 px-3 py-2.5"}>
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0">
        <h3 className="font-semibold text-blue-300">Per-class training validation</h3>
        {current&&<p className="mt-1 text-xs text-gray-400">Recorded during training on the sealed validation set. Separate from held-out test and checkpoint re-evaluation.</p>}
      </div>
      {current&&<div role="group" aria-label="Validation checkpoint" className="flex flex-wrap gap-1 rounded-md bg-gray-800/70 p-1">
        {(['best','last'] as const).map(item=><button key={item} type="button" aria-pressed={role===item}
          disabled={!checkpoints?.[item]} onClick={()=>setSelection(item)}
          className={'min-h-9 rounded px-3 text-xs font-medium focus-visible:ring-2 focus-visible:ring-blue-400 disabled:opacity-50 '+(item===role?'bg-blue-700 text-white':'text-gray-300 hover:bg-gray-700')}>
          {item==='best'?'Best checkpoint':'Last checkpoint'}
          {checkpoints?.[item]&&<span className="ml-1 tabular-nums"> · Epoch {checkpoints[item]!.epoch+offset}</span>}
        </button>)}
      </div>}
    </div>
    {current?<div className="space-y-3">
      <p className="text-xs text-gray-300">{current.images.toLocaleString()} validation {current.images===1?'image':'images'} · Epoch {current.epoch+offset} · {result.verification==='verified'?'Verified retained evidence':'Recorded retained evidence'}</p>
      <TrainerClassMetrics rows={current.classes} segmentation={segmentation}/>
    </div>:<div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-2">
      <p className="text-sm text-gray-400">{evidence&&'status' in evidence?'The class report exceeded the retained summary capacity.':'Per-class epoch metrics were not retained for this run.'} Existing aggregate scores remain available.</p>
      {!result.workspace_state&&<button type="button" className="min-h-9 text-xs text-blue-300 underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-blue-400" onClick={onEvaluate}>Evaluate checkpoint for per-class results</button>}
    </div>}
  </section>
}
