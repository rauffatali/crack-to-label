import {useState} from 'react'
import type {TrainerPreparationFailure,TrainerSubmission} from '../../api/client'

type Guidance={reason:string;action:string}
const guidance:Record<string,Guidance>={
  local_insufficient_memory:{reason:'Insufficient available system RAM',action:'Free system memory and retry preparation. This is host RAM, not GPU VRAM.'},
  local_worker_memory_limit:{reason:'Estimated memory exceeds the CPU worker limit',action:'Edit the configuration to use a smaller model, image size or batch.'},
  local_insufficient_disk:{reason:'Insufficient free disk space',action:'Free space on the storage volume or review unused resources in Manage storage, then retry.'},
  local_dataset_storage_limit:{reason:'The dataset exceeds the local publication size limit',action:'Select a smaller training dataset or use a supported preparation profile.'},
  publication_capacity:{reason:'Prepared dataset capacity reached',action:'Review Manage storage for unused resources. Only reclaim datasets that are no longer needed.'},
  publication_too_large:{reason:'The dataset exceeds the publication limits',action:'Check the selected dataset size and file count before preparing a smaller dataset.'},
  invalid_assets:{reason:'The prepared asset inventory does not meet the publication requirements',action:'Review the dataset and its preparation limits. Do not manually edit sealed files.'},
  budget_unknown:{reason:'The storage inventory could not be safely verified',action:'Review Manage storage before attempting another preparation. Do not manually remove managed files.'},
  gpu_workload_ineligible:{reason:'The selected GPU does not meet the admission requirements',action:'Free GPU memory or select a supported device and training configuration.'},
  cuda_out_of_memory:{reason:'CUDA ran out of GPU memory',action:'Reduce batch size or image size, or enable AMP in a new experiment.'},
  cuda_amp_incompatible:{reason:'The AMP compatibility check failed',action:'Choose full precision in a new experiment.'},
  unsupported_preparation_geometry:{reason:'The annotation geometry cannot be represented safely by the selected training task',action:'Review the affected images for ambiguous box/polygon pairs, multipart masks or unsupported image formats. Correct the source and create a new snapshot.'},
  ambiguous_training_geometry_representations:{reason:'Box and polygon representations cannot be uniquely reconciled',action:'Review the affected annotation and its instance identities. Correct the source and create a new snapshot.'},
  invalid_training_source_geometry:{reason:'A source annotation contains invalid geometry',action:'Review the affected annotation, correct the source and create a new snapshot.'},
  invalid_normalized_geometry:{reason:'The converted annotation is outside the normalized coordinate bounds',action:'Review the affected source annotation and image dimensions before creating a new snapshot.'},
  duplicate_instance:{reason:'The source annotation contains conflicting instance identities',action:'Review the affected image, correct the conflicting instances and create a new snapshot.'},
  invalid_class_mapping:{reason:'The annotation class mapping is inconsistent',action:'Review approved labels and the frozen class map before creating a new snapshot.'},
  unsupported_training_source_geometry:{reason:'The source geometry kind is not supported by the selected task',action:'Review the selected model task and the affected annotation.'},
  forbidden_training_geometry_conversion:{reason:'The requested geometry conversion is not permitted',action:'Select compatible annotations or a model with the appropriate task.'},
  deferred_training_geometry_conversion:{reason:'The required geometry conversion is not supported',action:'Review the affected image and choose compatible training geometry.'},
  invalid_training_geometry_metadata:{reason:'The sealed image metadata is inconsistent',action:'Review the affected image and create a new verified snapshot if necessary.'},
  trusted_checkpoint_unavailable:{reason:'The selected pretrained checkpoint is unavailable',action:'Return to configuration and select or acquire a supported checkpoint.'},
  untrusted_checkpoint:{reason:'The checkpoint does not match the trusted model identity',action:'Select the verified checkpoint for this model. Do not bypass checkpoint verification.'},
  checkpoint_unreadable:{reason:'The managed checkpoint could not be read safely',action:'Check that the verified checkpoint is available and readable, then retry.'},
  checkpoint_too_large:{reason:'The checkpoint exceeds the supported size limit',action:'Select a checkpoint supported by the configured training profile.'},
  checkpoint_changed_during_identity:{reason:'The checkpoint changed during identity verification',action:'Wait until the checkpoint is stable or acquire a verified copy.'},
  invalid_checkpoint_identity:{reason:'The checkpoint content identity is invalid',action:'Acquire or select the verified checkpoint for this model.'},
  checkpoint_identity_digest_mismatch:{reason:'The checkpoint identity digest is inconsistent',action:'Acquire or select a verified checkpoint. Do not bypass verification.'},
  training_plan_snapshot_not_found:{reason:'The selected sealed snapshot is unavailable',action:'Review the dataset selection before preparing again.'},
  training_plan_snapshot_mismatch:{reason:'The selected snapshot does not match the training plan',action:'Review the frozen dataset selection and prepare a verified plan.'},
  training_plan_split_mismatch:{reason:'The saved split does not match the sealed training inputs',action:'Review the training and validation membership before preparing again.'},
  retry_initialization_changed:{reason:'The original checkpoint or initialization changed',action:'Review the original experiment and its checkpoint before retrying.'},
  snapshot_corrupt:{reason:'The sealed dataset failed integrity verification',action:'Review the affected snapshot and source inputs. Create a new snapshot if the original cannot be verified.'},
  snapshot_changed:{reason:'A sealed input no longer matches its recorded identity',action:'Review the affected snapshot. Do not edit its managed files.'},
  unsafe_snapshot:{reason:'A sealed input could not be read safely',action:'Review the saved snapshot and create a new verified snapshot if necessary.'},
  publication_corrupt:{reason:'A prepared dataset failed integrity verification',action:'Review Manage storage and the prepared dataset. Do not manually edit managed files.'},
  publication_changed:{reason:'The prepared dataset no longer matches the expected inputs',action:'Review the saved preparation before retrying.'},
  publication_conflict:{reason:'The expected prepared dataset could not be verified or reused',action:'Review the saved preparation and storage status before retrying.'},
  plan_binding_mismatch:{reason:'The prepared dataset does not match the immutable training plan',action:'Review the saved configuration and dataset selection. Do not bypass verification.'},
  host_profile_unavailable:{reason:'The selected compute profile or device is unavailable',action:'Refresh compute capabilities and check the selected device before retrying.'},
  provider_quota_exceeded:{reason:'A configured resource or workload limit was exceeded',action:'Review the model, dataset, epochs and batch size against the supported limits.'},
  executor_unavailable:{reason:'The selected execution environment is unavailable',action:'Check the configured device and execution environment before retrying.'},
  provider_preflight_failed:{reason:'A required input or execution check did not pass',action:'Review the saved configuration, checkpoint and dataset. Retry only after resolving the issue.'},
  composition_eligibility_changed:{reason:'A composed input is no longer eligible',action:'Review the affected source and its current approval or feedback. Freeze a new eligible composition and prepare it again.'},
  evaluation_dataset_overlap:{reason:'Confirmed overlap with training or validation',action:'Select a new test snapshot from independent sources.'},
  evaluation_image_match_suspected:{reason:'Possible copy of a training or validation image',action:'Check the origin of both images and select a test snapshot from independently sourced data.'},
  evaluation_independence_unverified:{reason:'Test independence could not be verified',action:'Check the reported image or retained model lineage before choosing a test snapshot.'},
  trainer_submission_failed:{reason:'Preparation failed without a specific recorded cause',action:'Copy the diagnostic details when reporting the failure.'},
}
const defaultGuidance:Guidance={reason:'Preparation failed',action:'Review the failed phase and error code before retrying. Copy the diagnostic details when reporting the issue.'}

function bytes(value:number){
  const gib=2**30,mib=2**20,kib=2**10
  if(value===0)return '0 B'
  if(value>=gib)return (value/gib).toFixed(2)+' GiB'
  if(value>=mib)return (value/mib).toFixed(2)+' MiB'
  if(value>=kib)return (value/kib).toFixed(2)+' KiB'
  return value.toLocaleString()+' B'
}
type Fact=[string,string]
type Evidence={headline:Fact[];facts:Fact[];action?:string;reason?:string}
function evidence(failure:TrainerPreparationFailure):Evidence{
  const comparison=(required:number,available:number,availableLabel='Available'):Fact[]=>[
    ['Required',bytes(required)],[availableLabel,bytes(available)],['Shortfall',bytes(Math.max(0,required-available))]]
  switch(failure.kind){
    case 'ram':{
      const required=2*failure.dataset_bytes+failure.worker_bytes+failure.reserve_bytes
      return {headline:comparison(required,failure.available_bytes),facts:[
        ['Sealed dataset size',bytes(failure.dataset_bytes)],
        ['Dataset allowance (2 x size)',bytes(2*failure.dataset_bytes)],
        ['Training worker budget',bytes(failure.worker_bytes)],
        ['System reserve',bytes(failure.reserve_bytes)]],
        action:'Free at least '+bytes(required-failure.available_bytes)+' of additional system RAM, preferably with extra headroom, then retry preparation.'}
    }
    case 'disk':return {headline:comparison(failure.required_bytes,failure.available_bytes),facts:[],
      action:'Free at least '+bytes(failure.required_bytes-failure.available_bytes)+' on the storage volume and retry. Manage storage can identify unused datasets.'}
    case 'cpu_memory':case 'dataset_size':case 'publication_bytes':
      return {headline:[['Required',bytes(failure.required_bytes)],['Limit',bytes(failure.limit_bytes)],['Over limit',bytes(failure.required_bytes-failure.limit_bytes)]],facts:[]}
    case 'gpu_memory':return {headline:[],facts:[
      ['GPU total memory',failure.total_mib.toLocaleString()+' MiB'],
      ['Minimum total memory',failure.required_total_mib.toLocaleString()+' MiB'],
      ['GPU free memory',failure.free_mib.toLocaleString()+' MiB'],
      ['Minimum free memory',failure.required_free_mib.toLocaleString()+' MiB']],
      reason:'The selected GPU does not meet the admission requirements',
      action:'Free GPU memory if the free-memory threshold is unmet, or choose a supported GPU and configuration.'}
    case 'publication_count':return {headline:[['Reserved datasets',failure.current_count.toLocaleString()],['Limit',failure.limit_count.toLocaleString()]],facts:[]}
    case 'file_count':return {headline:[['Required files',failure.required_count.toLocaleString()],['Limit',failure.limit_count.toLocaleString()]],facts:[]}
    case 'member':return {headline:[],facts:[
      ['Affected image',failure.image_name??failure.image_id],
      ['Image in preparation',failure.image_index.toLocaleString()+' of '+failure.image_count.toLocaleString()],
      ...(failure.annotation_index!==undefined?[['Geometry entry',failure.annotation_index.toLocaleString()] as Fact]:[]),
      ...(failure.geometry_detail?[['Geometry issue',failure.geometry_detail] as Fact]:[]),
      ['Sealed image ID',failure.image_id]]}
    case 'composition_input':return {headline:[],facts:[
      ['Affected image',failure.image_name],['Source project',failure.source_scope],
      ['Membership',failure.contribution==='new'?'New source':'Replay']]}
    case 'independent_test':return {headline:[],facts:[['Verification detail',failure.detail]]}
    case 'asset':return {headline:[],facts:[['Affected prepared file',failure.asset_name]]}
    default:return {headline:[],facts:[]}
  }
}

export function PreparationFailureDetails({job,phase,id}:{job:TrainerSubmission;phase:string;id:string}){
  const code=job.error??'unknown'
  const details=job.preparation_failure?.code===code&&job.preparation_failure.schema_version===1
    ? evidence(job.preparation_failure):null
  const advice=guidance[code]??defaultGuidance
  const reason=details?.reason??advice.reason
  const action=details?.action??advice.action
  const [copyState,setCopyState]=useState('')
  async function copy(){
    const lines=[phase,reason,'Error code: '+code,'Recorded at: '+job.updated_at,
      ...(details?[...details.headline,...details.facts].map(([label,value])=>label+': '+value):['Detailed measurements were not recorded for this attempt.']),
      'How to resolve: '+action]
    try{await navigator.clipboard.writeText(lines.join('\n'));setCopyState('Diagnostic details copied.')}
    catch{setCopyState('Clipboard unavailable. You can select and copy the details above.')}
  }
  return <section id={id} aria-label="Failure details" className="ml-8 mt-2 space-y-3 rounded-md border border-red-900/80 bg-gray-900/70 p-3 sm:p-4">
    <h4 className="text-sm font-semibold text-red-200">{reason}</h4>
    {details&&details.headline.length>0&&<dl className="grid grid-cols-1 gap-2 sm:grid-cols-3">
      {details.headline.map(([label,value])=><div key={label} className="min-w-0 rounded border border-gray-700/80 bg-gray-800/50 px-3 py-2">
        <dt className="text-xs text-gray-300">{label}</dt>
        <dd className={'break-words text-lg font-semibold tabular-nums '+(['Shortfall','Over limit'].includes(label)?'text-red-200':'text-gray-100')}>{value}</dd>
      </div>)}
    </dl>}
    {details&&details.facts.length>0&&<dl className="space-y-1.5 text-sm">
      {details.facts.map(([label,value])=><div key={label} className="grid gap-0.5 sm:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)] sm:gap-3">
        <dt className="text-gray-400">{label}</dt><dd className="min-w-0 break-all text-gray-100 sm:text-right">{value}</dd>
      </div>)}
    </dl>}
    {!details&&<p className="text-sm text-gray-400">Detailed measurements were not recorded for this attempt.</p>}
    {details&&<p className="text-xs text-gray-400">
      {['composition_input','independent_test'].includes(job.preparation_failure?.kind??'')?
        'Recorded at the time of failure.':'Recorded at failure; current resource availability may differ.'}
    </p>}
    <div className="space-y-1"><h5 className="text-sm font-medium text-gray-100">How to resolve</h5><p className="text-sm text-gray-300">{action}</p></div>
    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-gray-700 pt-2 text-xs">
      <span className="min-w-0 break-all text-gray-400">Error code: <code className="text-gray-200">{code}</code></span>
      <button type="button" className="btn-ghost text-xs" onClick={()=>void copy()}>Copy diagnostic details</button>
    </div>
    {copyState&&<p role="status" className="text-xs text-gray-300">{copyState}</p>}
  </section>
}
