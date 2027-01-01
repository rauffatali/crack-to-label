import { useEffect, useState } from 'react'
import { api, type TrainerContext, type TrainerEvaluationActivity } from '../../api/client'

// The owner hint is advisory. Completion triggers a fresh scientific read;
// a status response never supplies metrics or authorizes model use.
export function useEvaluationCompletion(authority:TrainerContext,pending:boolean,busy:boolean,
  refresh:()=>void,sourceRunId?:string){
  const [activity,setActivity]=useState<TrainerEvaluationActivity|null>(null)
  const [statusError,setStatusError]=useState(false)
  useEffect(()=>{
    if(!pending){setActivity(null);setStatusError(false);return}
    if(busy)return
    const request=new AbortController()
    let timer:ReturnType<typeof setTimeout>
    const poll=async()=>{
      if(authority.evaluation_status_version!==1){refresh();return}
      try{
        const value=await api.getTrainerEvaluationStatus(authority,sourceRunId,request.signal)
        if(request.signal.aborted)return
        setStatusError(false)
        if(!value.evaluation_pending){refresh();return}
        setActivity(value.evaluation)
        timer=setTimeout(poll,3000)
      }catch{
        if(request.signal.aborted)return
        setStatusError(true)
        timer=setTimeout(poll,5000)
      }
    }
    timer=setTimeout(poll,3000)
    return()=>{request.abort();clearTimeout(timer)}
  },[authority,pending,busy,refresh,sourceRunId])
  return {activity:pending?activity:null,statusError:pending&&statusError}
}
