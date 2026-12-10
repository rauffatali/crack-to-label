import { create } from 'zustand'

// In-memory display data only. Project path, authoritative scope and the
// server's instance-bound control token fence every reuse. No persisted
// credentials or scientific authority are introduced by this cache.
type Binding={path:string;scope:string;token:string}
type Cache={binding:Binding|null;generation:number;values:Map<string,unknown>;ui:Map<string,unknown>}
export const useTrainerReadCache=create<Cache>(()=>({binding:null,generation:0,values:new Map(),ui:new Map()}))
type Pending={generation:number;controller:AbortController;promise:Promise<unknown>}
const pending=new Map<string,Pending>()
const MAX_VALUES=32
const MAX_PENDING=12
const state=()=>useTrainerReadCache.getState()

export function bindTrainerCache(path:string|null|undefined,scope:string,token:string){
  if(!path)return
  const old=state().binding
  if(old?.path===path&&old.scope===scope&&old.token===token)return
  for(const entry of pending.values())entry.controller.abort()
  pending.clear()
  useTrainerReadCache.setState(current=>({binding:{path,scope,token},generation:current.generation+1,values:new Map(),ui:new Map()}))
}

export function forgetTrainerCache(scope?:string){
  const current=state()
  if(scope&&current.binding?.scope!==scope)return
  for(const entry of pending.values())entry.controller.abort()
  pending.clear()
  useTrainerReadCache.setState({generation:current.generation+1,values:new Map()})
}

export function peekTrainerDisplay<T>(scope:string,key:string):T|undefined{
  const current=state()
  return current.binding?.scope===scope?current.values.get(key) as T|undefined:undefined
}

export function saveTrainerDisplay<T>(scope:string,key:string,value:T,generation=state().generation){
  const current=state()
  if(current.binding?.scope!==scope||current.generation!==generation)return
  const values=new Map(current.values)
  values.delete(key);values.set(key,value)
  while(values.size>MAX_VALUES)values.delete(values.keys().next().value!)
  useTrainerReadCache.setState({values})
}

export function trainerGeneration(){return state().generation}

export function peekTrainerUi<T>(path:string|null|undefined,key:string):T|undefined{
  const current=state()
  return path&&current.binding?.path===path?current.ui.get(key) as T|undefined:undefined
}

export function saveTrainerUi<T>(scope:string,key:string,value:T){
  const current=state()
  if(current.binding?.scope!==scope)return
  const ui=new Map(current.ui)
  ui.set(key,value)
  while(ui.size>MAX_VALUES)ui.delete(ui.keys().next().value!)
  useTrainerReadCache.setState({ui})
}

function aborted(){return new DOMException('Trainer read cancelled','AbortError')}
function consume<T>(promise:Promise<T>,signal:AbortSignal){
  if(signal.aborted)return Promise.reject(aborted())
  return new Promise<T>((resolve,reject)=>{
    const cancel=()=>reject(aborted())
    signal.addEventListener('abort',cancel,{once:true})
    promise.then(resolve,reject).finally(()=>signal.removeEventListener('abort',cancel))
  })
}

// Revalidate on navigation; concurrent consumers of the same scoped read
// share a bounded request. A departing consumer does not cancel other readers.
// Mutation/project invalidation aborts the underlying request and fences its
// publication, even if a transport delivers the old response afterward.
export function readTrainerDisplay<T>(scope:string,key:string,signal:AbortSignal,read:(signal:AbortSignal)=>Promise<T>):Promise<T>{
  if(signal.aborted)return Promise.reject(aborted())
  const current=state()
  if(current.binding?.scope!==scope)return read(signal)
  const generation=current.generation
  const existing=pending.get(key)
  if(existing?.generation===generation)return consume(existing.promise as Promise<T>,signal)
  if(pending.size>=MAX_PENDING)return read(signal).then(value=>{
    if(state().generation!==generation)throw aborted()
    return value
  })
  const controller=new AbortController()
  const promise=Promise.resolve().then(()=>read(controller.signal)).then(value=>{
    if(controller.signal.aborted||state().generation!==generation)throw aborted()
    saveTrainerDisplay(scope,key,value,generation)
    return value
  }).finally(()=>{
    if(pending.get(key)?.controller===controller)pending.delete(key)
  })
  pending.set(key,{generation,controller,promise})
  return consume(promise,signal)
}
