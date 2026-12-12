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
  const automaticHint = explicit?.length === 0 ? 'This provider manages device selection'
    : availableGPU ? 'GPU available' + (runtime?.cuda_name ? ' · ' + runtime.cuda_name : '')
    : ''
  const options: InferenceDevice[] = ['auto', 'cpu', 'cuda']
  if (runtime?.available.includes('mps') || device === 'mps') options.push('mps')
  return <div className="w-full min-w-0 space-y-2">
    <label className="flex items-center justify-between gap-2 text-xs font-semibold text-gray-200">
      <span className="shrink-0">Inference device</span>
      <select aria-label="Inference device" aria-describedby="device-readiness"
        className="input min-w-0 max-w-[23rem] text-sm font-normal focus-visible:ring-2 focus-visible:ring-blue-400"
        value={device} disabled={busy || !runtime}
        onChange={event => select(event.target.value as InferenceDevice)}>
        {options.map(kind => {
          const why = reason(kind)
          const name = kind === 'cuda' && runtime?.cuda_name ? ' · ' + runtime.cuda_name : ''
          return <option key={kind} value={kind} disabled={Boolean(why)}>
            {labels[kind]}{name}{why ? ' — ' + why : ''}
          </option>
        })}
      </select>
    </label>
    <div className="flex flex-wrap items-center justify-end gap-2">
      <p id="device-readiness" role="status" className="mr-auto min-w-0 flex-1 basis-32 text-xs leading-4 text-gray-300">
        {busy ? 'Waiting for the model…' : issue || readiness || (device === 'auto' && automaticHint)}
      </p>
      <button type="button" className="btn-secondary" onClick={close} disabled={busy}>Cancel</button>
      <button type="button" className="btn-primary" disabled={busy || Boolean(issue || readiness)}
        onClick={() => void load()}>
        {busy ? 'Loading…' : preview ? 'Preview model' : 'Load model'}
      </button>
    </div>
  </div>
}
