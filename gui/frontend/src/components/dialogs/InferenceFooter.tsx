import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import type { DeviceCapabilities, InferenceDevice } from '../../types'

type Props = {
  device: InferenceDevice
  select: (value: InferenceDevice) => void
  supported?: string[]
  explicit?: string[]
  readiness: string
  busy: boolean
  preview: boolean
  load: () => Promise<void>
  close: () => void
}

const labels = { auto: 'Auto', cpu: 'CPU', cuda: 'GPU (CUDA)', mps: 'Apple GPU (MPS)' }

export default function InferenceFooter({device, select, supported, explicit, readiness, busy, preview, load, close}: Props) {
  const [runtime, setRuntime] = useState<DeviceCapabilities | null>()
  useEffect(() => {
    const controller = new AbortController()
    api.getInferenceDevices(controller.signal).then(data => {
      if (!controller.signal.aborted) setRuntime(data)
    }).catch(() => { if (!controller.signal.aborted) setRuntime(null) })
    return () => controller.abort()
  }, [])

  function reason(kind: InferenceDevice) {
    if (runtime === undefined) return 'Checking devices…'
    if (!runtime) return 'Device check failed. Reopen the dialog to retry.'
    if (kind === 'auto') {
      return runtime.available.some(value => !supported || supported.includes(value)) ? '' : 'No compatible device'
    }
    if (!runtime.available.includes(kind)) return 'Unavailable on this computer'
    if (!supported) return 'Choose a model first'
    if (explicit?.length === 0) return 'This provider requires Auto'
    if (explicit && !explicit.includes(kind)) return 'Unsupported by this model'
    return ''
  }

  const issue = reason(device)
  const availableGPU = runtime?.available.includes('cuda') && supported?.includes('cuda')
  const options: InferenceDevice[] = ['auto', 'cpu', 'cuda']
  if (runtime?.available.includes('mps') || device === 'mps') options.push('mps')
  const providerManaged = explicit?.length === 0
  const detail = issue ? <span>{issue}</span>
    : device === 'cpu' ? 'CPU inference (no GPU acceleration).'
    : device === 'cuda' ? <span>{runtime?.cuda_name || 'NVIDIA GPU (CUDA)'}</span>
    : device === 'mps' ? 'Apple GPU acceleration (MPS).'
    : providerManaged ? 'This provider manages device selection.'
    : availableGPU ? <>GPU available: <span className="text-gray-200">{runtime?.cuda_name || 'CUDA'}</span></>
    : 'Auto selects the best available compatible device.'
  const unavailableLabel = (why: string) => {
    if (why === 'Unavailable on this computer') return 'Unavailable'
    if (why === 'This provider requires Auto') return 'Auto only'
    if (why === 'Unsupported by this model') return 'Unsupported'
    if (why === 'Choose a model first') return 'Select model'
    if (why === 'No compatible device') return 'No device'
    return 'Unavailable'
  }
  const noChoice = options.every(kind => Boolean(reason(kind)))
  return <div className="w-full min-w-0 space-y-1.5">
    <fieldset role="radiogroup" aria-labelledby="inference-device-label" aria-describedby="device-detail"
      tabIndex={noChoice && !busy ? 0 : undefined} className="min-w-0 focus-visible:outline focus-visible:outline-2 focus-visible:outline-blue-400">
      <legend id="inference-device-label" className="sr-only">Inference device</legend>
      <div className="flex min-w-0 flex-col gap-1 sm:flex-row sm:items-center sm:gap-3">
        <span aria-hidden="true" className="shrink-0 text-xs font-semibold text-gray-200">Inference device</span>
        <div className={`grid min-w-0 flex-1 gap-0.5 rounded-md border border-gray-700 bg-gray-900 p-0.5 ${options.length === 4 ? 'grid-cols-2 sm:grid-cols-4' : 'grid-cols-3'}`}>
          {options.map(kind => {
            const why = reason(kind)
            return <label key={kind} title={why || labels[kind]} className="relative min-w-0">
              <input type="radio" name="inference-device" value={kind} aria-label={labels[kind]}
                aria-describedby={why ? `inference-device-reason-${kind}` : 'device-detail'}
                checked={device === kind} disabled={busy || Boolean(why)}
                onChange={() => select(kind)}
                className="peer absolute inset-0 z-10 m-0 h-full w-full cursor-pointer opacity-0 disabled:cursor-not-allowed" />
              <span className="flex min-h-9 min-w-0 flex-col items-center justify-center rounded border border-transparent px-1.5 py-1 text-center text-xs font-semibold leading-tight text-gray-300 peer-hover:bg-gray-700 peer-checked:border-blue-400 peer-checked:bg-blue-600 peer-checked:text-white peer-focus-visible:ring-2 peer-focus-visible:ring-blue-300 peer-focus-visible:ring-offset-1 peer-focus-visible:ring-offset-gray-900 peer-disabled:opacity-60 peer-disabled:peer-hover:bg-transparent peer-disabled:peer-checked:border-amber-400 peer-disabled:peer-checked:bg-gray-700">
                <span>{labels[kind]}</span>
                {why && <span className="mt-0.5 text-[11px] font-normal leading-3">{unavailableLabel(why)}</span>}
              </span>
              {why && <span id={`inference-device-reason-${kind}`} className="sr-only">{why}</span>}
            </label>
          })}
        </div>
      </div>
    </fieldset>
    <p id="device-detail" role="status" className={`min-w-0 break-words text-xs leading-4 ${issue ? 'text-amber-200' : 'text-gray-400'}`}>
      {detail}
    </p>
    <div className="flex flex-wrap items-center justify-end gap-2">
      <p id="device-readiness" role="status" className="mr-auto min-w-0 flex-1 basis-32 text-xs leading-4 text-gray-300 empty:hidden">
        {busy ? 'Waiting for the model…' : readiness}
      </p>
      <button type="button" className="btn-secondary" onClick={close} disabled={busy}>Cancel</button>
      <button type="button" className="btn-primary" disabled={busy || Boolean(issue || readiness)}
        onClick={() => void load()}>
        {busy ? 'Loading…' : preview ? 'Preview model' : 'Load model'}
      </button>
    </div>
  </div>
}
