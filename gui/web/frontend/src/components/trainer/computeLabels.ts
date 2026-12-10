import {useEffect,useState} from 'react'
import {api,type TrainerContext} from '../../api/client'
import {peekTrainerDisplay,readTrainerDisplay} from '../../api/trainerReadCache'

export const labelProfile=(profile:string|null|undefined)=>profile==='strict-linux-cpu-v1'?'Local (isolated Linux CPU)':
  profile==='trusted-local-v1'?'Local':profile||'Execution profile unavailable'

type DeviceLabel={id:string;label:string}
export function labelDevice(device:string|null|undefined,devices:readonly DeviceLabel[]=[]){
  if(device==='cpu')return 'CPU'
  if(!device)return 'Device unavailable'
  return devices.find(item=>item.id===device)?.label??
    (/^GPU-[0-9a-f-]+$/i.test(device)?'CUDA · recorded device (name unavailable)':'Device identity unavailable')
}

export function useRecordedDeviceLabels(authority:TrainerContext|null,device:string|null|undefined){
  const scope=authority?.project_scope
  const [labels,setLabels]=useState<{scope:string;devices:DeviceLabel[]}|null>(null)
  useEffect(()=>{
    if(!authority||!scope||authority.compute_labels_version!==1||!device?.startsWith('GPU-'))return
    const controller=new AbortController()
    const cached=peekTrainerDisplay<DeviceLabel[]>(scope,'compute-labels')
    if(cached)setLabels({scope,devices:cached})
    void readTrainerDisplay(scope,'compute-labels',controller.signal,signal=>api.getTrainerComputeLabels(authority,signal))
      .then(devices=>{if(!controller.signal.aborted)setLabels({scope,devices})})
      .catch(()=>{/* Recorded UUID remains available in technical provenance. */})
    return()=>controller.abort()
  },[authority,scope,device])
  return labels&&labels.scope===scope?labels.devices:[]
}
