import {useEffect,useState} from 'react'
import {Link} from 'react-router-dom'
import {api,type TrainerAuthority,type TrainerLineagePhase,type TrainerResults} from '../../api/client'
import TrainerTrainingTrends from './TrainerTrainingTrends'

type Result=Extract<TrainerResults,{kind:'training'}>
const labels:Record<TrainerLineagePhase['mode'],string>={initial:'Initial training',same_dataset:'Same dataset',expanded:'Expanded dataset',recovery:'Recovered training'}
export default function TrainerCumulativeHistory({result,authority}:{result:Result;authority:TrainerAuthority}){
  const [phases,setPhases]=useState<TrainerLineagePhase[]>([])
  const [phaseId,setPhaseId]=useState(result.run_id)
  const [selected,setSelected]=useState<Result|null>(result)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const [refresh,setRefresh]=useState(0)
  useEffect(()=>{
    const request=new AbortController()
    setError('')
    void api.getTrainerLineage(authority,result.run_id,request.signal).then(value=>{
      if(request.signal.aborted)return
      if(value.at(-1)?.output_sha256!==result.output_sha256||
          value.at(-1)?.to_epoch!==result.continuation?.target_epoch)throw new Error('History identity mismatch')
      setPhases(value)
    }).catch(()=>{if(!request.signal.aborted)setError('Cumulative lineage could not be verified.')})
    return()=>request.abort()
  },[authority.project_scope,authority.control_token,result.run_id,result.output_sha256,result.continuation?.target_epoch,refresh])
  const phase=phases.find(item=>item.run_id===phaseId)
  useEffect(()=>{
    if(phaseId===result.run_id){setSelected(result);setBusy(false);return}
    setSelected(null)
    if(!phase?.output_sha256){setBusy(false);return}
    const request=new AbortController()
    setBusy(true)
    void api.getTrainerResults(authority.project_scope,phaseId,request.signal).then(value=>{
      if(request.signal.aborted)return
      if(value.kind!=='training'||value.verification!=='verified'||value.project_scope!==authority.project_scope||
        value.run_id!==phaseId||value.output_sha256!==phase.output_sha256||
        value.epochs.length!==phase.to_epoch-phase.from_epoch+1)throw new Error('Historical result identity mismatch')
      setSelected(value)
    }).catch(()=>{if(!request.signal.aborted)setSelected(null)}).finally(()=>{if(!request.signal.aborted)setBusy(false)})
    return()=>request.abort()
  },[phaseId,phase?.output_sha256,phase?.from_epoch,phase?.to_epoch,authority.project_scope,result])
  const visible=phaseId===result.run_id?result:selected?.run_id===phaseId?selected:null
  const offset=phaseId===result.run_id?result.continuation?.source_epoch??0:phase?phase.from_epoch-1:0
  return <section className="space-y-4 min-w-0" aria-label="Cumulative training history">
    <div className="panel space-y-3 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div><h3 className="text-lg font-semibold">Cumulative history</h3>
          <p className="text-sm text-gray-400">Epochs 1 - {result.continuation?.target_epoch}. Each phase retains its own dataset, results and checkpoint selection.</p></div>
        <button className="btn-secondary min-h-9" type="button" onClick={()=>setRefresh(x=>x+1)}>Refresh lineage</button>
      </div>
      {error&&<p role="alert" className="text-sm text-amber-200">{error}</p>}
      {!error&&!phases.length&&<p role="status" className="text-sm text-gray-400">Reading immutable phase history...</p>}
      {!!phases.length&&<div className="overflow-x-auto"><table className="w-full min-w-[560px] text-left text-sm">
        <thead className="text-xs text-gray-400"><tr><th scope="col" className="p-2">Phase</th><th scope="col" className="p-2">Epoch range</th><th scope="col" className="p-2">Train / val</th><th scope="col" className="p-2">State</th><th scope="col" className="p-2">Evidence</th></tr></thead>
        <tbody>{phases.map((item,index)=><tr key={item.run_id} className={'border-t border-gray-700 '+(item.run_id===phaseId?'bg-blue-950/40':'')}>
          <th scope="row" className="p-2 font-medium">{index+1}. {labels[item.mode]}</th>
          <td className="p-2 tabular-nums">{item.from_epoch} - {item.to_epoch}</td>
          <td className="p-2 tabular-nums">{item.train_count} / {item.validation_count}</td>
          <td className="p-2">{item.state==='SUCCEEDED'?'Completed':item.state.toLowerCase()}</td>
          <td className="p-2"><div className="flex flex-wrap gap-2">
            <button className="btn-secondary min-h-8 px-2 py-1 text-xs" aria-pressed={item.run_id===phaseId} onClick={()=>setPhaseId(item.run_id)}>Show phase</button>
            {item.run_id!==result.run_id&&<Link className="text-blue-300 underline" to={'/trainer?view='+(item.output_sha256?'results':'runs')+'&run='+item.run_id}>Open run</Link>}
          </div></td>
        </tr>)}</tbody>
      </table></div>}
      <p className="text-xs text-gray-400">Charts use cumulative epoch numbers but do not join across phase boundaries. Interrupted phases without verified metrics are shown as unavailable; no missing values are inferred.</p>
    </div>
    {busy?<p role="status">Verifying phase metrics...</p>:visible?
      <TrainerTrainingTrends rows={visible.epochs} bestEpoch={visible.checkpoints.best?.epoch} epochOffset={offset}/>:
      <p className="panel p-4 text-sm text-gray-300">Verified epoch metrics are unavailable for this phase.</p>}
  </section>
}
