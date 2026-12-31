import type {TrainerStorageItem} from './client'

export function datasetDate(value?:string|null){
  if(!value)return ''
  const date=new Date(value)
  return Number.isFinite(date.getTime())?date.toLocaleString(undefined,{dateStyle:'medium',timeStyle:'short'}):''
}

export function datasetName(item:TrainerStorageItem|undefined,fallback='Frozen dataset'){
  return item?.details?.name||fallback
}

export function newestDatasetFirst(a:TrainerStorageItem,b:TrainerStorageItem){
  const time=(item:TrainerStorageItem)=>Date.parse(item.details?.last_used_at||item.details?.created_at||'')||0
  return time(b)-time(a)||a.id.localeCompare(b.id)
}

export function datasetOption(item:TrainerStorageItem|undefined,index:number){
  const detail=item?.details
  return [datasetName(item,'Frozen dataset '+(index+1)),
    detail?.member_count!=null?detail.member_count.toLocaleString()+' images':'',
    detail?.class_count!=null?detail.class_count+' classes':'',
    datasetDate(detail?.last_used_at||detail?.created_at)].filter(Boolean).join(' \u00b7 ')
}
