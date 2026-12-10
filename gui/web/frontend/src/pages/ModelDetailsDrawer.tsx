import { useEffect, useRef, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

/** Native modal keeps the underlying workspace inert and returns keyboard focus on close. */
export default function ModelDetailsDrawer({children,close,busy,compact=false}:{
  children:ReactNode;close:()=>void;busy:boolean;compact?:boolean
}){
  const dialog=useRef<HTMLDialogElement>(null)
  const closeButton=useRef<HTMLButtonElement>(null)
  useEffect(()=>{
    const node=dialog.current
    if(!node)return
    const opener=document.activeElement instanceof HTMLElement?document.activeElement:null
    node.showModal()
    closeButton.current?.focus({preventScroll:true})
    return()=>{
      if(node.open)node.close()
      if(opener?.isConnected)opener.focus({preventScroll:true})
    }
  },[])
  // Portal out of the workspace's space-y layout: its sibling margins can
  // otherwise offset a top-layer dialog and hide the end of a viewport-height drawer.
  return createPortal(<dialog ref={dialog} aria-label={compact?'Use for annotation':'Model details'}
    onCancel={event=>{event.preventDefault();if(!busy)close()}}
    className={`fixed overflow-hidden border-gray-700 bg-gray-900 p-0 text-gray-100 shadow-2xl backdrop:bg-black/60 ${compact
      ?'inset-0 m-auto max-h-[calc(100dvh_-_2rem)] w-[calc(100%_-_2rem)] max-w-lg rounded-lg border'
      :'inset-y-0 left-auto right-0 m-0 h-[100dvh] max-h-none w-full max-w-[46rem] border-l'}`}>
    <div className={`flex min-h-0 flex-col ${compact?'max-h-[calc(100dvh_-_2rem)]':'h-full'}`}>
      <header className="flex min-h-14 shrink-0 items-center justify-between gap-3 border-b border-gray-700 bg-gray-900 px-4 py-2 sm:px-5">
        <span className="text-sm font-semibold">{compact?'Use for annotation':'Model details'}</span>
        <button ref={closeButton} type="button" className="btn-secondary min-h-10" disabled={busy} onClick={close}
          aria-label={compact?'Close annotation controls':'Close details'}>{compact?'Close':'Close details'}</button>
      </header>
      <div data-testid={compact?'annotation-controls-body':'model-details-body'} className="min-h-0 min-w-0 flex-1 space-y-3 overflow-y-auto overflow-x-hidden p-4 sm:p-5">{children}</div>
    </div>
  </dialog>,document.body)
}
