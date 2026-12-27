import type {TrainerRun,TrainerSubmission,TrainerArchiveEntry} from '../api/client'

export const runLabels:Record<TrainerRun['state'],string>={
  CREATED:'Created',STARTING:'Starting',RUNNING:'Running',CANCEL_REQUESTED:'Cancellation requested',
  SUCCEEDED:'Succeeded',FAILED:'Failed',CANCELLED:'Cancelled',INTERRUPTED:'Interrupted',
}
export const receiptLabels:Record<TrainerSubmission['status'],string>={
  preparing:'Preparing',running:'Running',cancel_requested:'Cancellation requested',finished:'Succeeded',
  failed:'Failed',cancelled:'Cancelled',preparation_unverified:'Preparation ownership unverified',
  preparation_ready:'Ready to train',run_associated:'Run created before launch',
  interrupted:'Preparation interrupted',requires_intervention:'Manual intervention required',
}
export type Attempt={
  key:string;group:string;name:string;model?:string;receipt?:TrainerSubmission;run?:TrainerRun;
  kind:'training'|'evaluation'|'probe';created:string;updated:string;label:string;
}
export type Experiment={key:string;name:string;attempts:Attempt[];evaluations:Attempt[]}

export function evaluationSource(attempt:Attempt){
  if(attempt.kind!=='evaluation')return undefined
  const recorded=attempt.run?.evaluation_source_run_id
  const requested=attempt.receipt?.evaluation_source_run_id
  if(recorded&&requested&&recorded!==requested)return undefined
  const source=recorded||requested
  return source&&source!==attempt.run?.run_id?source:undefined
}

export function evaluationTitle(attempt:Attempt){
  if(attempt.run?.evaluation_intake_id || attempt.receipt?.evaluation_intake_id) return 'Validation evaluation · Imported weights'
  const dataset=attempt.run?.evaluation_dataset??attempt.receipt?.evaluation_dataset
  const role=attempt.run?.evaluation_checkpoint_role??attempt.receipt?.evaluation_checkpoint_role
  const title=dataset==='independent_test'?'Held-out test evaluation':
    dataset==='training_validation'?'Validation evaluation':'Checkpoint evaluation'
  return title+(role?' · '+(role==='best'?'Best':'Last')+' checkpoint':'')
}
export type CleanupChoice={key:string;name:string;entry:TrainerArchiveEntry;setup?:TrainerSubmission}
export const archiveKey=(entry:TrainerArchiveEntry)=>`${entry.kind}:${entry.id}`
export const sameEntry=(a:TrainerArchiveEntry,b:TrainerArchiveEntry)=>a.kind===b.kind&&a.id===b.id&&
  a.revision===b.revision&&a.run_id===b.run_id&&a.run_revision===b.run_revision
export const sameChoice=(a:CleanupChoice,b:CleanupChoice)=>sameEntry(a.entry,b.entry)&&
  a.setup?.updated_at===b.setup?.updated_at&&a.setup?.status===b.setup?.status
const date=(value:string)=>Date.parse(value)||0
const short=(value:string)=>value.slice(0,12)

export function mergeRun(old:TrainerRun|undefined,next:TrainerRun){
  return old&&old.revision>next.revision?old:next
}

export function buildExperiments(receipts:TrainerSubmission[],runs:TrainerRun[]):Experiment[]{
  const byRun=new Map<string,TrainerRun>(),byReceipt=new Map(receipts.map(row=>[row.submission_id,row]))
  const receiptOrder=new Map(receipts.map((row,index)=>[row.submission_id,index]))
  for(const run of runs)byRun.set(run.run_id,mergeRun(byRun.get(run.run_id),run))
  for(const receipt of receipts){
    const run=receipt.associated_run
    if(run&&run.run_id===receipt.run_id&&run.submission_id===receipt.submission_id)
      byRun.set(run.run_id,mergeRun(byRun.get(run.run_id),run))
  }
  function root(receipt:TrainerSubmission):string{
    const seen=new Set<string>()
    let current=receipt
    while(!seen.has(current.submission_id)){
      if(current.experiment_id)return 'submission:'+current.experiment_id
      seen.add(current.submission_id)
      const parent=current.preparation_retry_of||(current.retry_of?byRun.get(current.retry_of)?.submission_id:null)
      if(!parent)return current.retry_of?'run:'+current.retry_of:'submission:'+current.submission_id
      const next=byReceipt.get(parent)
      if(!next)return 'submission:'+parent
      current=next
    }
    return 'submission:'+receipt.submission_id
  }
  const attempts:Attempt[]=[],matched=new Set<string>()
  for(const receipt of receipts){
    const candidate=receipt.run_id?byRun.get(receipt.run_id):undefined
    const run=candidate?.submission_id===receipt.submission_id?candidate:undefined
    if(run)matched.add(run.run_id)
    const group=root(receipt)
    const kind=receipt.kind==='evaluation'?'evaluation':'training'
    const label=run&&run.revision>=(receipt.run_revision??0)?
      receipt.status==='requires_intervention'&&run.revision===receipt.run_revision&&
        !['FAILED','CANCELLED','SUCCEEDED'].includes(run.state)?receiptLabels[receipt.status]:runLabels[run.state]:
      receipt.status==='interrupted'&&receipt.run_id?'Interrupted':receiptLabels[receipt.status]
    attempts.push({key:'submission:'+receipt.submission_id,group,receipt,run,kind,
      name:receipt.experiment_name||byReceipt.get(group.slice('submission:'.length))?.experiment_name||
        (kind==='evaluation'?'Checkpoint evaluation':receipt.model||'Training experiment'),
      model:receipt.model,created:receipt.created_at,updated:run?.updated_at??receipt.updated_at,label})
  }
  for(const run of byRun.values()){
    if(matched.has(run.run_id))continue
    const kind=run.evaluation_source_run_id||run.evaluation_intake_id?'evaluation':run.execution_kind==='contract_probe'?'probe':'training'
    const group=run.submission_id?'submission:'+run.submission_id:'run:'+run.run_id
    const name=kind==='evaluation'?'Checkpoint evaluation':kind==='probe'?'Contract probe':'Ultralytics training'
    attempts.push({key:'run:'+run.run_id,group,run,kind,name,created:run.created_at,
      updated:run.updated_at??run.finished_at??run.created_at,label:runLabels[run.state]})
  }
  const parents=new Map(attempts.filter(attempt=>attempt.kind==='training'&&attempt.run).map(attempt=>[attempt.run!.run_id,attempt]))
  const groups=new Map<string,Attempt[]>(),evaluations=new Map<string,Attempt[]>()
  for(const attempt of attempts){
    const parent=parents.get(evaluationSource(attempt)??'')
    if(parent){
      evaluations.set(parent.group,[...(evaluations.get(parent.group)??[]),attempt])
    }else groups.set(attempt.group,[...(groups.get(attempt.group)??[]),attempt])
  }
  return [...groups].map(([key,rows])=>{
    // Receipt pages are newest-first even when creation timestamps tie.
    // Updating an older attempt must not make it the current attempt.
    const order=(attempt:Attempt)=>receiptOrder.get(attempt.receipt?.submission_id??'')??Number.MAX_SAFE_INTEGER
    rows.sort((a,b)=>date(b.created)-date(a.created)||order(a)-order(b)||date(b.updated)-date(a.updated)||a.key.localeCompare(b.key))
    const named=rows.find(row=>row.receipt?.experiment_name)
    const name=named?.name??(rows[0].kind==='evaluation'?evaluationTitle(rows[0]):rows[0].name)+(rows[0].receipt?'':' · '+short(rows[0].run!.run_id))
    const children=(evaluations.get(key)??[]).sort((a,b)=>date(b.created)-date(a.created)||order(a)-order(b)||a.key.localeCompare(b.key))
    return {key,name,attempts:rows,evaluations:children}
  }).sort((a,b)=>date(b.attempts[0].created)-date(a.attempts[0].created)||a.key.localeCompare(b.key))
}

export function entryFor(attempt:Attempt):TrainerArchiveEntry|null{
  const {receipt,run}=attempt
  if(receipt){
    if(receipt.run_id&&(!run||run.run_id!==receipt.run_id||run.submission_id!==receipt.submission_id))return null
    if(!receipt.run_id&&run)return null
    return {kind:'submission',id:receipt.submission_id,revision:receipt.revision,
      run_id:run?.run_id??null,run_revision:run?.revision??null}
  }
  if(!run||run.submission_id)return null
  return {kind:'run',id:run.run_id,revision:run.revision,run_id:null,run_revision:null}
}

export function cleanupChoice(attempt:Attempt,name:string):CleanupChoice|null{
  const entry=entryFor(attempt)
  if(!entry)return null
  const {receipt,run}=attempt
  if(run){
    const eligible=run.archive_eligible??(['SUCCEEDED','FAILED','CANCELLED'].includes(run.state)&&
      (!!run.process_exit||run.state==='CANCELLED'&&run.started_at===null))
    if(!eligible)return null
  }else if(receipt){
    if(['preparation_ready','preparation_unverified'].includes(receipt.status)&&receipt.kind==='training')
      return {key:attempt.key,name,entry,setup:receipt}
    if(!['failed','cancelled','interrupted'].includes(receipt.status))return null
  }else return null
  return {key:attempt.key,name,entry}
}
