import { useState, useEffect, useCallback } from 'react'
import ModalShell from './ModalShell'
import { useStore } from '../../store'
import { api, isCheckpointTrustAckError } from '../../api/client'
import type { AICategory, AIModelInfo, AIConfig } from '../../types'

function formatDevices(devices: string[]): string {
  return (devices || [])
    .map((d) => String(d).trim().toUpperCase())
    .filter(Boolean)
    .join(' / ')
}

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
  anchorRect?: { left: number; top: number; width: number; height: number } | null
  anchorAlign?: 'center' | 'right'
}

export default function AIModelDialog({ onClose, anchorRect = null, anchorAlign = 'center' }: AIModelDialogProps) {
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
  const [weights, setWeights] = useState<'pretrained' | 'custom'>('pretrained')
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

  const loadCategories = useCallback(async () => {
    setLoading(true)
    try {
      const cats = await api.getAICategories(backendFilter)
      setCategories(cats)
      const firstAvail = cats.find((c) => c.available)?.name ?? cats[0]?.name ?? ''
      const existing = await api.getAIConfig()
      setCategory((current) => {
        if (existing?.category && cats.some((c) => c.name === existing.category && c.available)) {
          return existing.category
        }
        if (current && cats.some((c) => c.name === current && c.available)) {
          return current
        }
        return firstAvail
      })
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load AI categories'
      addToast(msg, 'error')
    } finally {
      setLoading(false)
    }
  }, [addToast, backendFilter])

  useEffect(() => {
    void loadCategories()
    void loadAIStatus()
  }, [loadCategories, loadAIStatus])

  useEffect(() => {
    if (!category) return
    let cancelled = false
    ;(async () => {
      try {
        const list = await api.getAIModels(category, backendFilter)
        if (cancelled) return
        setModels(list)
        const cfg = await api.getAIConfig()
        if (cfg && cfg.category === category && list.some((m) => m.name === cfg.model)) {
          setModelName(cfg.model)
          setSize(cfg.size)
          setWeights(cfg.weights === 'custom' ? 'custom' : 'pretrained')
          setCustomPath(cfg.custom_path ?? '')
        } else if (list.length) {
          const m = list[0]
          setModelName(m.name)
          setSize(m.default_size)
          setWeights('pretrained')
          setCustomPath('')
        }
      } catch {
        setModels([])
      }
    })()
    return () => {
      cancelled = true
    }
  }, [category, backendFilter])

  const selectedModel = models.find((m) => m.name === modelName)
  const selectedModelSource = selectedModel?.source || ''
  const selectedRepository = selectedModel?.repository_ids?.[size] || selectedModel?.repository_id || ''
  const categoryMeta = categories.find((c) => c.name === category)
  const categoryOk = Boolean(categoryMeta?.available)
  const canApply =
    Boolean(category && modelName && size) &&
    categoryOk &&
    (weights !== 'custom' || (customPath.trim().length > 0 && trustAcknowledged))

  useEffect(() => {
    setTrustAcknowledged(false)
  }, [category, modelName, size, weights, customPath])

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
      if (!status) {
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
        if (s.loaded) {
          setAIConfigStore(body)
          addToast(`Model loaded: ${s.model ?? body.model}`, 'success', 4000)
          onClose()
        } else {
          addToast(s.message || 'Model loading failed.', 'error', 10_000)
        }
        return
      }
      await new Promise((r) => setTimeout(r, 450))
    }
    addToast('Model load still running — check the toolbar status badge.', 'warning', 6000)
    onClose()
  }

  const handleApply = async () => {
    if (!category || !modelName || !size) {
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
      await api.setAIConfig(body)
      await waitForModelLoad(body)
      return
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to apply AI config'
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
      setAuthOpen(false)
      setApplying(true)
      await api.setAIConfig({ ...pendingBody, load_attempt_id: authAttemptId ?? undefined })
      if (!result.persistence_confirmed) {
        addToast(result.message, 'warning', 10_000)
      }
      await waitForModelLoad(pendingBody)
      return
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Hugging Face authentication failed.'
      setAuthError(msg)
    } finally {
      setAuthBusy(false)
      setApplying(false)
    }
  }

  return (
    <>
    <ModalShell
      title="AI model"
      onClose={onClose}
      widthClass="w-[min(300px,95vw)]"
      anchorRect={anchorRect}
      anchorAlign={anchorAlign}
      footer={
        <>
          <button type="button" className="btn-secondary" onClick={onClose} disabled={applying}>
            Cancel
          </button>
          <button
            type="button"
            className="btn-primary"
            onClick={() => void handleApply()}
            disabled={applying || loading || !canApply}
            title={!categoryOk ? 'This category has no models in this environment' : undefined}
          >
            {applying ? 'Applying…' : 'Apply & load'}
          </button>
        </>
      }
    >
      {loading ? (
        <p className="text-sm text-gray-400 flex items-center gap-2">
          <span className="spinner-sm" /> Loading catalog…
        </p>
      ) : (
        <div className="space-y-3 text-sm">
          {aiStatus && (
            <div className="rounded-md border border-gray-700 bg-gray-900/60 px-3 py-2">
              <p className="text-[10px] uppercase tracking-wide text-gray-500 mb-1">Model load status</p>
              {aiStatus.loaded_model && <div>Loaded model · {aiStatus.loaded_model.model}
                {aiStatus.loaded_model.preview ? ' · preview' : ''}{aiStatus.loaded_model.device ? ` · ${aiStatus.loaded_model.device}` : ''}
              </div>}
              {aiStatus.requested_model && (aiStatus.loading || aiStatus.error_code) &&
                <div>Requested model · {aiStatus.requested_model.model}</div>}
              {aiStatus.loading && (
                <div
                  className="w-full h-2 bg-gray-800 rounded overflow-hidden mb-1.5"
                  role="progressbar"
                  aria-valuenow={Math.round((aiStatus.progress ?? 0) * 100)}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <div
                    className="h-full bg-blue-600 transition-[width] duration-300"
                    style={{ width: `${Math.min(100, Math.max(0, Math.round((aiStatus.progress ?? 0) * 100)))}%` }}
                  />
                </div>
              )}
              <p className="text-xs text-gray-300 leading-snug">
                {aiStatus.message ||
                  (aiStatus.loaded && aiStatus.model
                    ? `Ready: ${aiStatus.model}`
                    : 'No model loaded')}
              </p>
              {aiStatus.supports_prompt !== undefined && (
                <p className="text-[10px] text-gray-500 mt-1">
                  Prompt guidance: {aiStatus.supports_prompt ? 'supported' : 'not supported'}
                </p>
              )}
            </div>
          )}

          {category && !categoryOk && (
            <p className="text-xs text-amber-200/90 bg-amber-950/50 border border-amber-800/60 rounded px-2 py-2 leading-snug">
              This category has no registered models in this Python environment (missing optional deps or empty
              catalog). Pick another category or install dependencies — see backend logs.
            </p>
          )}

          <div>
            <span className="label-text">Backend</span>
            <select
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
            <select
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
            <select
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
              <p className="text-xs text-gray-500 mt-1">{selectedModel.description}</p>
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
            {selectedModel?.supported_devices?.length ? (
              <p className="text-[10px] text-gray-500 mt-1">
                Supported on: {formatDevices(selectedModel.supported_devices)}
              </p>
            ) : null}
          </div>

          <div>
            <span className="label-text">Size / checkpoint</span>
            <select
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

          <div>
            <span className="label-text">Weights</span>
            <div className="flex gap-4 mt-2">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="radio"
                  name="weights"
                  checked={weights === 'pretrained'}
                  onChange={() => setWeights('pretrained')}
                />
                Pretrained
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="radio"
                  name="weights"
                  checked={weights === 'custom'}
                  onChange={() => setWeights('custom')}
                />
                Custom file
              </label>
            </div>
          </div>

          {weights === 'custom' && (
            <div>
              <span className="label-text">Path to .pt / .pth</span>
              <div className="flex gap-2 mt-1">
                <input
                  type="text"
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
                    accept=".pt,.pth"
                    className="text-xs text-gray-300"
                    onChange={(e) => {
                      const f = e.target.files?.[0] ?? null
                      setWeightsFile(f)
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
        </div>
      )}
    </ModalShell>
    {authOpen && pendingBody && (
      <ModalShell
        title="Hugging Face access required"
        onClose={() => {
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
