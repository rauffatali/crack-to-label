import type {TrainerEvaluationConfig} from '../../api/client'
import {validEvaluationSettings} from '../../api/trainerPending'

export const shaPattern=/^[0-9a-f]{64}$/
export const receiptPattern=/^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/
const devicePattern=/^(cpu|GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$/
const MAX_DRAFT=65536

// Drafts are local presentation state, never approval or launch authority.
// Scope and immutable source output prevent reuse for a different experiment.
export function evaluationDraftKey(scope:string,run:string,output:string,version?:string){
  return shaPattern.test(scope)&&/^[0-9a-f]{32}$/.test(run)&&shaPattern.test(output)&&(!version||shaPattern.test(version))?
    'ctl:trainer:evaluation-draft:v1:'+scope+':'+run+':'+output+(version?':'+version:''):null
}
export function readDraft(key:string|null):unknown{
  if(!key)return null
  try{
    const raw=localStorage.getItem(key)
    return raw&&raw.length<=MAX_DRAFT?JSON.parse(raw):null
  }catch{return null}
}
export function writeDraft(key:string|null,value:unknown){
  if(!key)return false
  try{
    const raw=JSON.stringify(value)
    if(raw.length>MAX_DRAFT)return false
    localStorage.setItem(key,raw);return true
  }catch{return false}
}
export function clearDraft(key:string|null){
  if(key)try{localStorage.removeItem(key)}catch{/* Draft is not authority. */}
}
export interface EvaluationDraft{
  origin:string
  role:'best'|'last'
  dataset:'training_validation'|'independent_test'
  snapshot:string
  device:string
  settings:TrainerEvaluationConfig
  members:string[]
}
export function readEvaluationDraft(key:string|null):EvaluationDraft|null{
  const raw=readDraft(key)
  if(!raw||typeof raw!=='object'||Array.isArray(raw))return null
  const value=raw as Partial<EvaluationDraft>
  if(typeof value.origin!=='string'||value.origin.length>8192||
      (value.role!=='best'&&value.role!=='last')||
      (value.dataset!=='training_validation'&&value.dataset!=='independent_test')||
      typeof value.snapshot!=='string'||value.snapshot.length>64||
      typeof value.device!=='string'||!devicePattern.test(value.device)||
      !value.settings||!validEvaluationSettings(value.settings)||
      !['image_size','batch_size','confidence_ppm','iou_ppm','max_detections','seed','precision'].every(k=>k in value.settings!)||
      !Array.isArray(value.members)||value.members.length>95||value.members.some(id=>!shaPattern.test(id))||
      new Set(value.members).size!==value.members.length)return null
  return value as EvaluationDraft
}
export function readEvaluationReceipt(key:string|null){
  const value=readDraft(key?key+':receipt':null)
  return typeof value==='string'&&receiptPattern.test(value)?value:''
}

export interface SelectionDraft{binding:string;members:{id:string;identity:string}[]}
export function readSelectionDraft(key:string|null):SelectionDraft|null{
  const raw=readDraft(key)
  if(!raw||typeof raw!=='object'||Array.isArray(raw))return null
  const value=raw as Partial<SelectionDraft>
  if(typeof value.binding!=='string'||!shaPattern.test(value.binding)||!Array.isArray(value.members)||value.members.length>95||
      value.members.some(row=>!row||typeof row.id!=='string'||!shaPattern.test(row.id)||typeof row.identity!=='string'||!shaPattern.test(row.identity))||
      new Set(value.members.map(row=>row.id)).size!==value.members.length)return null
  return value as SelectionDraft
}
