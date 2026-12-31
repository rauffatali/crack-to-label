import {useState} from 'react'
import {Link} from 'react-router-dom'
import type {TrainerStorageItem,TrainerSnapshotDetails,TrainerPreviousSplit} from '../../api/client'
import {datasetDate,datasetName,datasetOption} from '../../api/trainerDatasetLabels'

export default function TrainerDatasetPicker({ids,items,selected,snapshot,disabled,onSelect,onReuse}:{
  ids:string[];items:TrainerStorageItem[];selected:string;snapshot:TrainerSnapshotDetails|null;
  disabled:boolean;onSelect:(id:string)=>void;onReuse:(split:TrainerPreviousSplit)=>void
}){
  const [splitChoice,setSplitChoice]=useState('')
  const item=items.find(row=>row.id===selected)
  const details=snapshot?.details??item?.details
  const splits=snapshot?.snapshot_id===selected?snapshot.previous_splits??[]:[]
  const composition=snapshot?.snapshot_id===selected && snapshot.composition?.kind==='adaptation'
  const choice=composition ? undefined : splits.find(row=>row.id===splitChoice)??splits[0]
  const alternatives=(details?.experiment_names??[]).filter(name=>name!==details?.name)
  const optionLabels=ids.map((id,index)=>datasetOption(items.find(row=>row.id===id),index))
  return <section aria-label="Reuse dataset" className="mt-3 space-y-3 rounded-md border border-gray-700 bg-gray-900/35 p-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <label htmlFor="trainer-dataset-picker" className="text-sm font-medium">Prepared dataset snapshot</label>
      <Link to="/trainer?view=storage&return=training" className="text-sm text-blue-300 underline underline-offset-2">Manage datasets</Link>
    </div>
    <select id="trainer-dataset-picker" className="input block w-full min-w-0" value={selected} disabled={disabled}
      onChange={event=>{setSplitChoice('');onSelect(event.target.value)}}>
      <option value="">Select a dataset</option>
      {ids.map((id,index)=><option value={id} key={id}>{optionLabels[index]}
        {optionLabels.filter(label=>label===optionLabels[index]).length>1?' (copy '+(index+1)+')':''}</option>)}
    </select>
    {!ids.length&&<p className="text-sm text-gray-400">No saved datasets available.</p>}
    {selected&&snapshot?.snapshot_id===selected&&<>
      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3 text-sm">
        <div><dt className="text-xs text-gray-400">Images</dt><dd className="font-semibold tabular-nums">{snapshot.members.length}</dd></div>
        <div><dt className="text-xs text-gray-400">Classes</dt><dd className="font-semibold tabular-nums">{snapshot.class_map.length}</dd></div>
        <div><dt className="text-xs text-gray-400">Snapshot created</dt><dd>{datasetDate(details?.created_at)||'Not recorded'}</dd></div>
      </dl>
      {alternatives.length>0&&<p className="text-xs text-gray-400 break-words">Also used by {alternatives.join(', ')}</p>}
      <p className="text-xs text-gray-400 break-words">Classes: {snapshot.class_map.map(row=>row.label).join(', ')}</p>
      {composition ? <p className="text-xs text-gray-400">Training and validation membership is frozen with this composition.</p> : choice?<div className="space-y-2 border-t border-gray-700 pt-3">
        <div className="flex flex-wrap items-end gap-2">
          <label className="min-w-0 flex-1 text-xs text-gray-400">Previous saved split
            <select aria-label="Previous saved split" className="input mt-1 block w-full" value={choice.id}
              disabled={disabled} onChange={event=>setSplitChoice(event.target.value)}>
              {splits.map(row=><option key={row.id} value={row.id}>{row.name} - {row.train_member_ids.length} train / {row.validation_member_ids.length} validation - {datasetDate(row.created_at)}</option>)}
            </select>
          </label>
          <button type="button" className="btn-secondary min-h-10 text-xs" disabled={disabled} onClick={()=>onReuse(choice)}>Reuse previous split</button>
        </div>
        <p className="text-xs text-gray-400">Restores the exact saved image assignments. You can still review and edit them before preparation.</p>
      </div>:<p className="text-xs text-gray-400">No previous training split is recorded for this snapshot.</p>}
      <p className="text-xs text-gray-400">{item?.details?.prepared_publications
        ?'Prepared files exist for this snapshot. Compatibility is verified during preparation.'
        :'The sealed snapshot is reusable; compatible prepared files will be checked during preparation.'}</p>
      <details className="text-xs text-gray-400">
        <summary className="cursor-pointer">Dataset identity and technical details</summary>
        <p className="mt-2 break-all">Snapshot ID: {selected}</p>
        {item&&<p>Saved as {datasetName(item)}</p>}
      </details>
    </>}
  </section>
}
