import { useState, useEffect } from 'react'
import { useRegisteredModels } from './RegisteredModels'
import InferenceFooter from './InferenceFooter'
import { devicePreference, rememberDevice, modelPreference, rememberModel, type ModelSource } from '../../lib/sessionPersistence'
import { modelLakeError } from '../../api/client'
import ModalShell from './ModalShell'
import { useStore } from '../../store'
import { api, isCheckpointTrustAckError } from '../../api/client'
import type { AICategory, AIModelInfo, AIConfig } from '../../types'

function formatBackend(backend?: string): string {
  const value = String(backend || 'native').trim().toLowerCase()
  if (value === 'hf') return 'Hugging Face Transformers'
  if (value === 'native') return 'Source'
  if (value === 'ultralytics') return 'Ultralytics'
  if (value === 'torchvision') return 'Torchvision'
  if (value === 'roboflow') return 'Roboflow'
  return value
}

function formatModelSource(model?: AIModelInfo): string {
  if (!model) return ''
  const explicitLabel = String(model.source_label || '').trim()
  if (explicitLabel) return explicitLabel
  const backend = formatBackend(model.backend)
  const runner = String(model.runner_key || '').trim()
  if (runner) return `${backend} | ${runner.toUpperCase()}`
  return backend
}

const backendFilters = [
  { value: 'all', label: 'All' },
  { value: 'native', label: 'Source' },
  { value: 'hf', label: 'Hugging Face' },
  { value: 'ultralytics', label: 'Ultralytics' },
  { value: 'torchvision', label: 'Torchvision' },
  { value: 'roboflow', label: 'Roboflow' },
]

interface AIModelDialogProps {
  onClose: () => void
  initialModel?: string
}

export default function AIModelDialog({ onClose, initialModel }: AIModelDialogProps) {
  const [preference] = useState(modelPreference)
  const [device, setDevice] = useState(devicePreference)
  const [source, setSource] = useState<ModelSource>(initialModel ? 'registered' : preference.source)
  const [reference, setReference] = useState(initialModel ?? preference.reference)
  const addToast = useStore((s) => s.addToast)
  const loadAIStatus = useStore((s) => s.loadAIStatus)
  const setAIConfigStore = useStore((s) => s.setAIConfig)
  const aiStatus = useStore((s) => s.aiStatus)

  const [categories, setCategories] = useState<AICategory[]>([])
  const [models, setModels] = useState<AIModelInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [applying, setApplying] = useState(false)

  const [backendFilter, setBackendFilter] = useState('all')
  const [category, setCategory] = useState('')
  const [modelName, setModelName] = useState('')
  const [size, setSize] = useState('')
  const weights = source === 'custom' ? 'custom' : 'pretrained'
  const [customPath, setCustomPath] = useState('')
  const [trustAcknowledged, setTrustAcknowledged] = useState(false)
  const canBrowseWeights = typeof window !== 'undefined' && typeof window.ctl?.browseWeightsPath === 'function'
  const canUploadWeights = typeof window !== 'undefined' && !canBrowseWeights
  const [uploadingWeights, setUploadingWeights] = useState(false)
  const [weightsFile, setWeightsFile] = useState<File | null>(null)
  const [authOpen, setAuthOpen] = useState(false)
  const [authToken, setAuthToken] = useState('')
  const [showAuthToken, setShowAuthToken] = useState(false)
  const [authBusy, setAuthBusy] = useState(false)
  const [authError, setAuthError] = useState('')
  const [authAccount, setAuthAccount] = useState<string | null>(null)
  const [authAttemptId, setAuthAttemptId] = useState<string | null>(null)
  const [pendingBody, setPendingBody] = useState<AIConfig | null>(null)

  useEffect(() => { void loadAIStatus() }, [loadAIStatus])

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    Promise.all([api.getAICategories(backendFilter), api.getAIConfig()]).then(([cats, existing]) => {
      if (cancelled) return
      setCategories(cats)
      const available = (value?: string) => cats.some(item => item.name === value && item.available)
      setCategory(current => available(current) ? current : existing && available(existing.category)
        ? existing.category : cats.find(item => item.available)?.name ?? cats[0]?.name ?? '')
    }).catch(() => {
      if (!cancelled) {
        setCategories([])
        setCategory('')
        addToast('Failed to load AI categories', 'error')
      }
    }).finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [addToast, backendFilter])

  useEffect(() => {
    let cancelled = false
    setModels([])
    setModelName('')
    setCustomPath('')
    if (!category) return
    // Publish options and defaults together so a late response cannot replace a user choice.
    Promise.all([api.getAIModels(category, backendFilter), api.getAIConfig()]).then(([list, cfg]) => {
      if (cancelled) return
      const saved = cfg?.category === category && list.find(model => model.name === cfg.model)
      const model = saved || list[0]
      setModels(list)
      setModelName(model?.name ?? '')
      setSize(saved && cfg ? cfg.size : model?.default_size ?? '')
      setCustomPath(saved && cfg?.weights === 'custom' ? cfg.custom_path ?? '' : '')
    }).catch(() => { if (!cancelled) addToast('Failed to load AI models', 'error') })
    return () => { cancelled = true }
  }, [category, backendFilter, addToast])

  const selectedModel = models.find((m) => m.name === modelName)
  const selectedModelSource = selectedModel?.source || ''
  const selectedRepository = selectedModel?.repository_ids?.[size] || selectedModel?.repository_id || ''
  const categoryMeta = categories.find((c) => c.name === category)
  const categoryOk = Boolean(categoryMeta?.available)
  const canApply =
    Boolean(category && selectedModel?.sizes.includes(size)) &&
    categoryOk &&
    (weights !== 'custom' || (customPath.trim().length > 0 && trustAcknowledged))

  useEffect(() => {
    setTrustAcknowledged(false)
  }, [category, modelName, size, weights, customPath, device, backendFilter])

  useEffect(() => {
    if (!selectedModel) return
    if (!selectedModel.sizes.includes(size)) {
      setSize(selectedModel.default_size)
    }
  }, [selectedModel, size])

  const waitForModelLoad = async (body: AIConfig, attemptId?: string | null) => {
    const deadline = Date.now() + 120_000
    while (Date.now() < deadline) {
      await loadAIStatus()
      const status = useStore.getState().aiStatus
      if (!status || !attemptId || attemptId !== status.load_attempt_id) {
        addToast('Model status unavailable.', 'error', 10_000)
        return
      }
      if (!status.loading) {
        const s = status
        const authCodes = new Set([
          'missing_token',
          'invalid_token',
          'repository_access_required',
          'repository_access_pending',
          'repository_access_denied',
          'repository_terms_required',
        ])
        if (s.auth_required || authCodes.has(String(s.error_code || ''))) {
          setPendingBody(body)
          setAuthAttemptId(s.load_attempt_id ?? attemptId ?? null)
          setAuthError(s.message || 'Authentication is required for this model.')
          setAuthOpen(true)
          return
        }
        if (s.error_code) {
          addToast(s.message || 'Model loading failed.', 'error', 10_000)
          return
        }
        if (s.loaded && s.loaded_model?.generation === attemptId && s.loaded_model.model === body.model
            && s.loaded_model.scale === body.size && !s.loaded_model.version_id
            && s.loaded_model.requested_device === body.device && s.loaded_model.device
            && (body.device === 'auto' || body.device === s.loaded_model.device)
            && (body.weights === 'custom') === ['external_local', 'managed_upload'].includes(s.loaded_model.source_type ?? '')) {
          rememberModel(weights)
          setAIConfigStore(body)
          addToast(`Model loaded: ${s.model ?? body.model}`, 'success', 4000)
          onClose()
        } else {
          addToast('Could not confirm this load. Check the current model.', 'error', 10_000)
        }
        return
      }
      await new Promise((r) => setTimeout(r, 450))
    }
    addToast('Model load still running — check the toolbar status badge.', 'warning', 6000)
    onClose()
  }

  const handleApply = async () => {
    if (!canApply || !category || !modelName || !size) {
      addToast('Select category, model, and size.', 'warning')
      return
    }
    if (!categoryOk) {
      addToast('This category has no models available — choose another category.', 'warning')
      return
    }
    if (weights === 'custom' && !customPath.trim()) {
      addToast('Enter a path to custom weights (.pt / .pth).', 'warning')
      return
    }

    const body: AIConfig = {
      device,
      category,
      model: modelName,
      size,
      weights,
      custom_path: weights === 'custom' ? customPath.trim() : undefined,
      source_type:
        weights === 'custom'
          ? (customPath.trim().toLowerCase().startsWith('managed:') ? 'managed_upload' : 'external_local')
          : (selectedModel?.backend === 'hf' || selectedModel?.repository_id ? 'repository' : 'built_in'),
      trust_acknowledged: weights === 'custom' ? trustAcknowledged : false,
    }

    setApplying(true)
    try {
      const result = await api.setAIConfig(body)
      await waitForModelLoad(body, result.load_attempt_id)
      return
    } catch (err: unknown) {
      const code = (err as {response?: {data?: {detail?: {code?: string}}}})?.response?.data?.detail?.code
      const msg = code?.startsWith('annotation_device_') ? modelLakeError(err)
        : (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to apply AI config'
      addToast(msg, isCheckpointTrustAckError(err) ? 'warning' : 'error', 10_000)
    } finally {
      setApplying(false)
    }
  }

  const handleAuthSubmit = async () => {
    if (!pendingBody || !authToken.trim()) {
      setAuthError('Enter a Hugging Face access token.')
      return
    }
    setAuthBusy(true)
    setAuthError('')
    try {
      const result = await api.validateAIAuth({
        model_id: pendingBody.model,
        category: pendingBody.category,
        size: pendingBody.size,
        token: authToken,
        load_attempt_id: authAttemptId ?? undefined,
      })
      setAuthToken('')
      setShowAuthToken(false)
      if (!result.valid) {
        setAuthError(result.message)
        return
      }
      setAuthAccount(result.account ?? null)
      if (result.account) {
        addToast(`Authenticated Hugging Face account: ${result.account}`, 'success', 5000)
      }
      setApplying(true)
      const retry = await api.setAIConfig({ ...pendingBody, load_attempt_id: authAttemptId ?? undefined })
      setAuthOpen(false)
      if (!result.persistence_confirmed) {
        addToast(result.message, 'warning', 10_000)
      }
      await waitForModelLoad(pendingBody, retry.load_attempt_id)
      return
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Hugging Face authentication failed.'
      setAuthError(msg)
    } finally {
      setAuthBusy(false)
      setApplying(false)
    }
  }

  const current = aiStatus?.loaded_model
  const requested = aiStatus?.requested_model
  const registered = source === 'registered'
  const locked = applying || Boolean(aiStatus?.loading) || authOpen || uploadingWeights
  const lake = useRegisteredModels({enabled: registered, device, initial: reference, onSelect: setReference,
    busy: locked, setBusy: setApplying})
  const providerReadiness = loading ? 'Loading catalog…' : canApply ? ''
    : !selectedModel || !categoryOk ? 'Select an available model'
    : weights === 'custom' && !customPath.trim() ? 'Choose a checkpoint file'
    : weights === 'custom' && !trustAcknowledged ? 'Confirm checkpoint trust to continue'
    : 'Select a model size'
  const sourceName = current?.version_id ? current.source_label : current?.source_type === 'managed_upload'
    || current?.source_type === 'external_local' ? 'Custom file' : 'Pretrained'

  useEffect(() => {
    if (!aiStatus?.loading || applying) return
    const timer = window.setInterval(() => void loadAIStatus(), 800)
    return () => window.clearInterval(timer)
  }, [aiStatus?.loading, applying, loadAIStatus])

  async function unload() {
    if (!current?.version_id || locked) return
    setApplying(true)
    try {
      const authority = await api.getTrainerContext(undefined, false)
      await api.updateModelLake(authority, '/catalog/unload', {
        source_scope: current.project_scope, version_id: current.version_id, generation: current.generation,
      })
    } catch (error) {
      addToast(modelLakeError(error), 'error')
    } finally {
      await loadAIStatus()
      setApplying(false)
    }
  }

  return (
    <>
    <ModalShell
      title="AI model"
      onClose={onClose}
      containFocus={!authOpen}
      widthClass="w-[min(620px,95vw)] h-[min(620px,85vh)]"
      bodyClassName="flex flex-col overflow-hidden px-5 py-4"
      footer={<InferenceFooter device={device} select={value => {
        setDevice(value)
        rememberDevice(value)
        setTrustAcknowledged(false)
      }}
        supported={registered ? lake.supported : selectedModel?.supported_devices}
        explicit={registered ? lake.supported : selectedModel?.explicit_devices ?? selectedModel?.supported_devices}
        readiness={registered ? lake.readiness : providerReadiness}
        busy={locked} preview={registered && lake.preview} load={registered ? lake.load : handleApply} close={onClose} />}
    >
      <div className="mb-3 flex shrink-0 items-center justify-between gap-3 rounded-md border border-gray-700 bg-gray-900/60 px-3 py-2 text-xs leading-5">
        <div role="status" className="min-w-0 break-words text-gray-300">
          {aiStatus?.loaded && current ? <>
            <p className="font-semibold text-gray-100">
              {current.preview ? 'Loaded preview' : 'Loaded'} · {current.display_name || current.model}
            </p>
            <p>{[sourceName, current.family ? current.family.toUpperCase() + (current.scale ?? '') : current.scale,
              current.task, current.role, current.device?.toUpperCase()].filter(Boolean).join(' · ')}</p>
          </> : aiStatus && !aiStatus.loaded ? 'No model loaded' : 'Model status unavailable'}
          {(aiStatus?.loading || aiStatus?.error_code) && <p className="text-amber-200">
            {aiStatus.loading ? 'Loading' : 'Load failed'} · {requested?.display_name || requested?.model}
            {requested?.requested_device && ' · ' + requested.requested_device.toUpperCase()}
            {aiStatus.error_code && ' · ' + modelLakeError({ response: { data: { detail: { code: aiStatus.error_code } } } })}
          </p>}
          {aiStatus?.loading && <progress aria-label="Loading model" className="w-full" max={1}
            value={aiStatus.progress || undefined} />}
        </div>
        {current?.version_id && <button type="button" className="btn-secondary text-xs" disabled={locked}
          onClick={() => void unload()}>Unload</button>}
      </div>
      <div className="mb-3 grid shrink-0 grid-cols-3 gap-1 rounded-md bg-gray-900 p-1" role="group" aria-label="Model source">
        {([['pretrained', 'Pretrained'], ['registered', 'My Models'], ['custom', 'Custom File']] as const).map(([key, label]) =>
          <button key={key} type="button" aria-pressed={key === source} disabled={locked}
            className="min-h-9 rounded px-1 text-xs font-semibold text-gray-300 hover:bg-gray-700 aria-pressed:bg-blue-600 aria-pressed:text-white sm:text-sm"
            onClick={() => { setSource(key); setTrustAcknowledged(false) }}>{label}</button>)}
      </div>
      <div key={registered ? 'registered' : 'provider'} className="min-h-0 flex-1 overflow-y-auto [scrollbar-gutter:stable]">
      {registered ? lake.content : loading ? (
        <p className="text-sm text-gray-400 flex items-center gap-2">
          <span className="spinner-sm" /> Loading catalog…
        </p>
      ) : (
        <fieldset className="min-w-0 space-y-3 text-sm" disabled={locked}>
          {!category && <p role="alert" className="text-amber-200">No provider catalog available.</p>}
          {category && !categoryOk && (
            <p className="text-xs text-amber-200/90 bg-amber-950/50 border border-amber-800/60 rounded px-2 py-2 leading-snug">
              This category has no registered models in this Python environment (missing optional deps or empty
              catalog). Pick another category or install dependencies — see backend logs.
            </p>
          )}

          <div>
            <span className="label-text">Backend</span>
            <select aria-label="Backend"
              className="input mt-1"
              value={backendFilter}
              onChange={(e) => setBackendFilter(e.target.value)}
            >
              {backendFilters.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <span className="label-text">Category</span>
            <select aria-label="Category"
              className="input mt-1"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            >
              {categories.map((c) => (
                <option key={c.name} value={c.name} disabled={!c.available}>
                  {c.name}
                  {!c.available ? ' (unavailable)' : ''}
                </option>
              ))}
            </select>
          </div>

          <div>
            <span className="label-text">Model</span>
            <select aria-label="Model"
              className="input mt-1"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              disabled={!models.length}
            >
              {models.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name}
                </option>
              ))}
            </select>
            {selectedModel?.description && (
              <p className="text-xs text-gray-300 mt-1">{selectedModel.description}</p>
            )}
            {selectedModel?.gated && (
              <p className="text-xs text-amber-200/90 bg-amber-950/50 border border-amber-800/60 rounded px-2 py-2 mt-2 leading-snug">
                Gated Hugging Face repository. Access must be requested or accepted externally before a token can load this model.
              </p>
            )}
            {selectedModel?.provider && (
              <p className="text-[10px] text-gray-500 mt-1">
                Publisher: {selectedModel.provider}
              </p>
            )}
            {selectedModel?.backend && (
              <p className="text-[10px] text-gray-500 mt-1">
                Source:{' '}
                {selectedModelSource ? (
                  <a
                    href={selectedModelSource}
                    target="_blank"
                    rel="noreferrer"
                    className="text-blue-400 hover:text-blue-300 underline underline-offset-2"
                  >
                    {formatModelSource(selectedModel)}
                  </a>
                ) : (
                  formatModelSource(selectedModel)
                )}
              </p>
            )}
          </div>

          <div>
            <span className="label-text">Size / checkpoint</span>
            <select aria-label="Size / checkpoint"
              className="input mt-1 font-mono text-xs"
              value={size}
              onChange={(e) => setSize(e.target.value)}
              disabled={!selectedModel}
            >
              {(selectedModel?.sizes ?? []).map((s) => (
                <option key={s} value={s}>
                  {selectedModel?.size_labels?.[s] ? `${s} — ${selectedModel.size_labels[s]}` : s}
                </option>
              ))}
            </select>
          </div>

          {weights === 'custom' && (
            <div>
              <span className="label-text">Path to .pt / .pth</span>
              <div className="flex gap-2 mt-1">
                <input
                  type="text"
                  aria-label="Checkpoint path"
                  className="input flex-1 font-mono text-xs"
                  placeholder="D:\models\weights.pth"
                  value={customPath}
                  onChange={(e) => setCustomPath(e.target.value)}
                  spellCheck={false}
                />
                {canBrowseWeights && (
                  <button
                    type="button"
                    className="btn-secondary flex-shrink-0"
                    onClick={async () => {
                      const p = await window.ctl!.browseWeightsPath!()
                      if (p) setCustomPath(p)
                    }}
                  >
                    Browse…
                  </button>
                )}
              </div>
              {canUploadWeights && (
                <div className="mt-2 flex flex-wrap items-center gap-2">
                  <input
                    type="file"
                    aria-label="Upload checkpoint"
                    accept=".pt,.pth"
                    className="max-w-full text-xs text-gray-300"
                    onChange={(e) => {
                      const f = e.target.files?.[0] ?? null
                      setWeightsFile(f)
                      setTrustAcknowledged(false)
                      setCustomPath('')
                    }}
                  />
                  <button
                    type="button"
                    className="btn-secondary text-xs px-3 py-1.5"
                    disabled={!weightsFile || uploadingWeights}
                    onClick={async () => {
                      if (!weightsFile) return
                      setUploadingWeights(true)
                      try {
                        const res = await api.uploadCustomWeights(weightsFile)
                        if (!res?.ok || !res.path) {
                          addToast('Upload failed.', 'error')
                        } else {
                          setCustomPath(res.path)
                          addToast('Weights uploaded.', 'success', 2000)
                        }
                      } catch (err: unknown) {
                        const msg =
                          (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to upload weights'
                        addToast(msg, 'error')
                      } finally {
                        setUploadingWeights(false)
                      }
                    }}
                  >
                    {uploadingWeights ? 'Uploading…' : 'Upload'}
                  </button>
                </div>
              )}
              <p className="text-xs text-gray-500 mt-1">Path must be readable by the backend on this machine.</p>
              <div className="mt-3 rounded-md border border-amber-700/70 bg-amber-950/40 px-3 py-2.5">
                <p className="text-xs font-semibold text-amber-200">Security warning</p>
                <p className="mt-1 text-xs leading-snug text-amber-100/90">
                  PyTorch .pt and .pth checkpoint files may contain serialized Python objects that can execute code
                  when loaded. Only continue if this checkpoint came from a source you trust. Crack to Label has not
                  verified the checkpoint&apos;s contents.
                </p>
                <label className="mt-2 flex cursor-pointer items-start gap-2 text-xs text-gray-200">
                  <input
                    type="checkbox"
                    checked={trustAcknowledged}
                    onChange={(event) => setTrustAcknowledged(event.target.checked)}
                    className="mt-0.5"
                  />
                  <span>I trust the source of this checkpoint.</span>
                </label>
              </div>
            </div>
          )}
        </fieldset>
      )}
      </div>
    </ModalShell>
    {authOpen && pendingBody && (
      <ModalShell
        title="Hugging Face access required"
        containFocus
        onClose={() => {
          if (authBusy) return
          setAuthOpen(false)
          setAuthToken('')
          setShowAuthToken(false)
          setAuthError('')
        }}
        widthClass="w-[min(460px,95vw)]"
        footer={
          <>
            <button
              type="button"
              className="btn-secondary"
              disabled={authBusy}
              onClick={() => {
                setAuthOpen(false)
                setAuthToken('')
                setShowAuthToken(false)
              }}
            >
              Cancel
            </button>
            <button type="button" className="btn-primary" disabled={authBusy || !authToken.trim()} onClick={() => void handleAuthSubmit()}>
              {authBusy ? 'Validating…' : 'Validate & retry'}
            </button>
          </>
        }
      >
        <div className="space-y-3 text-sm">
          <p className="text-amber-200 leading-snug">
            {authError || 'This model uses a gated Hugging Face repository.'}
          </p>
          <p className="text-gray-300 leading-snug">
            Repository: <span className="font-mono text-xs">{selectedRepository || 'approved Hugging Face repository'}</span>
          </p>
          {selectedRepository && (
            <a
              href={`https://huggingface.co/${selectedRepository}`}
              target="_blank"
              rel="noreferrer"
              className="text-blue-300 underline underline-offset-2"
            >
              Open repository access guidance
            </a>
          )}
          <p className="text-gray-400 leading-snug">
            You must request access to, or accept the terms of, this repository on Hugging Face first. A valid token does not grant repository access.
          </p>
          <p className="text-gray-400 leading-snug">
            The validated token will be stored immediately as <code>HF_TOKEN</code> in the local plain-text project <code>.env</code> file. A minimally scoped read-only token is recommended.
          </p>
          {authAccount && <p className="text-green-300">Authenticated account: {authAccount}</p>}
          <div>
            <label className="label-text" htmlFor="hf-token-input">Hugging Face access token</label>
            <input
              id="hf-token-input"
              type={showAuthToken ? 'text' : 'password'}
              className="input mt-1 w-full font-mono text-xs"
              value={authToken}
              onChange={(e) => setAuthToken(e.target.value)}
              autoComplete="off"
              spellCheck={false}
              placeholder="hf_…"
            />
            <button
              type="button"
              className="text-[10px] text-blue-300 mt-1"
              onClick={() => setShowAuthToken((value) => !value)}
            >
              {showAuthToken ? 'Hide token' : 'Show token'}
            </button>
          </div>
          <p className="text-[10px] text-gray-500">
            Only the token is needed; do not enter a username, email, or password. The token is not saved in browser storage.
          </p>
        </div>
      </ModalShell>
    )}
    </>
  )
}
