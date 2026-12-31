import { useEffect, useRef, useState } from 'react'
import { api, type TrainerCapabilities } from '../../api/client'
import type { AIModelInfo } from '../../types'
import { FamilyCard } from './TrainerPresentation'
import { IcoCheck } from '../icons/Icons'

// Original Trainer task/backend filters and family cards. Only the current
// training capability endpoint authorizes selectable training targets.
const categories = ['Object Detection', 'Instance Segmentation', 'Semantic Segmentation'] as const
type Category = typeof categories[number]
type Target = TrainerCapabilities['models'][number]
const familyNames: Record<string, string> = { yolov8: 'YOLOv8', yolo11: 'YOLO11', yolo26: 'YOLO26' }
const sizeNames: Record<string, string> = { n: 'Nano', s: 'Small', m: 'Medium', l: 'Large', x: 'Extra large' }
const scaleOrder = ['n', 's', 'm', 'l', 'x']
const backendNames: Record<string, string> = {
  ultralytics: 'Ultralytics', hf: 'Hugging Face', native: 'Source', torchvision: 'Torchvision', roboflow: 'Roboflow',
}

function identityOf(target: Target) {
  // Resource parsing is a compatibility fallback for older capability fixtures.
  const match = /^(yolov8|yolo11|yolo26)([nsmlx])(-seg)?\.pt$/.exec(target.resource)
  if (!match) return null
  const identity = target.identity
  if (identity && (identity.provider_id !== 'ultralytics' || identity.model_family !== match[1]
    || identity.model_scale !== match[2] || identity.architecture_head !== (match[3] ? 'instance_segment' : 'detect'))) return null
  return { family: match[1], scale: match[2], category: categories[match[3] ? 1 : 0] }
}

type Family = { id: string; name: string; backend: string; category: Category; targets: Target[] }

function trainingFamilies(models: Target[]): Family[] {
  const families = new Map<string, Family>()
  for (const target of models) {
    const identity = identityOf(target)
    if (!identity) continue
    const id = identity.family + ':' + identity.category
    if (!families.has(id)) families.set(id, {
      id, name: familyNames[identity.family] + (identity.category === categories[0] ? ' Detection' : ' Segmentation'),
      backend: 'ultralytics', category: identity.category, targets: [],
    })
    families.get(id)!.targets.push(target)
  }
  return [...families.values()].map(family => ({
    ...family, targets: [...family.targets].sort((a, b) =>
      scaleOrder.indexOf(identityOf(a)!.scale) - scaleOrder.indexOf(identityOf(b)!.scale)),
  }))
}

export default function TrainerModelCatalog({ models, selected, disabled, loading, error, onSelect, onPendingChange }: {
  models: Target[]
  selected: string
  disabled: boolean
  loading: boolean
  error: string
  onSelect: (resource: string) => void
  onPendingChange: (pending: boolean) => void
}) {
  const families = trainingFamilies(models)
  const chosen = families.find(family => family.targets.some(target => target.resource === selected))
  const [category, setCategory] = useState<Category>(() => chosen?.category ?? categories[0])
  const [backend, setBackend] = useState('all')
  const [variants, setVariants] = useState<Record<string, string>>({})
  const [expandedFamilyId, setExpandedFamilyId] = useState<string | null>(null)
  const focusVariant = useRef<string | null>(null)
  const expandedId = expandedFamilyId ?? chosen?.id
  const expanded = families.find(family => family.id === expandedId)
  const pending = Boolean(expanded && (variants[expanded.id] ?? (chosen?.id === expanded.id ? selected : '')) !== selected)
  useEffect(() => { onPendingChange(pending) }, [pending, onPendingChange])
  const [catalog, setCatalog] = useState<{ category: Category; models: AIModelInfo[]; failed: boolean } | null>(null)
  useEffect(() => {
    if (loading || error) return
    let current = true
    void api.getAIModels(category).then(models => {
      if (current) setCatalog({ category, models, failed: false })
    }).catch(() => {
      if (current) setCatalog({ category, models: [], failed: true })
    })
    return () => { current = false }
  }, [category, loading, error])

  if (error || loading) return <section aria-label="Model and task" className="py-3">
    {error ? <p role="alert" className="text-sm text-amber-300">{error}</p>
      : <p role="status" className="text-sm text-gray-400">Loading training capabilities...</p>}
  </section>

  const taskFamilies = families.filter(family => family.category === category)
  const descriptors = catalog?.category === category ? catalog.models : []
  const otherFamilies: Family[] = descriptors.filter(descriptor => !taskFamilies.some(family =>
    descriptor.backend === 'ultralytics' && descriptor.name.toLowerCase() ===
      family.name.replace(/ Detection$/, '').toLowerCase()))
    .map(descriptor => ({
      id: category + ':' + (descriptor.backend ?? 'native') + ':' + descriptor.name,
      name: descriptor.name, backend: descriptor.backend ?? 'native', category, targets: [],
    }))
  const all = [...taskFamilies, ...otherFamilies]
  const backends = [...new Set(all.map(family => family.backend))]
  const visible = all.filter(family => backend === 'all' || family.backend === backend)
  return <section aria-label="Model and task" className="space-y-3">
    <div className="flex flex-wrap items-end justify-between gap-3">
      <div role="group" aria-label="Model category" className="flex flex-wrap gap-1">
        {categories.map(task => <button key={task} type="button" aria-pressed={task === category}
          className={task === category ? 'btn-primary' : 'btn-ghost'}
          onClick={() => { setCategory(task); setBackend('all') }}>{task}</button>)}
      </div>
      <label className="text-xs text-gray-400">Backend
        <select className="input mt-1 block min-w-[10rem]" value={backend} onChange={event => setBackend(event.target.value)}>
          <option value="all">All</option>
          {backends.map(id => <option key={id} value={id}>{backendNames[id] ?? id}</option>)}
        </select>
      </label>
    </div>
    {category === 'Semantic Segmentation' &&
      <p className="text-sm text-gray-400">Semantic segmentation models can be inspected, but training is not supported in this release.</p>}
    {chosen && <div className="rounded-md border border-blue-500/40 bg-blue-950/20 px-3 py-2 text-sm text-gray-200">
      Selected: <strong>{chosen.name}</strong> · {sizeNames[identityOf(chosen.targets.find(target => target.resource === selected)!)!.scale]}
      {chosen.category !== category && <span className="text-gray-400"> · {chosen.category}</span>}
    </div>}
    <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
      {visible.map(family => {
        const available = family.targets.some(target => target.checkpoint_supported)
        const isSelected = family.targets.some(target => target.resource === selected && target.checkpoint_supported)
        // Choosing a size is only a draft. The explicit checkmark commits it.
        const variant = variants[family.id] ?? (isSelected ? selected : '')
        const valid = family.targets.some(target => target.resource === variant && target.checkpoint_supported)
        const confirmed = valid && variant === selected
        const isExpanded = family.id === expandedId
        return <FamilyCard key={family.id} name={family.name} backend={backendNames[family.backend] ?? family.backend}
          category={family.category} available={available} selected={isSelected}>
          {!isExpanded ? <button type="button" className="btn-secondary mt-3 min-h-11 w-full"
            disabled={disabled} onClick={() => {
              focusVariant.current = family.id
              setExpandedFamilyId(family.id)
            }}>Select {family.name}</button> :
          <div className="mt-3 flex items-end gap-2">
            <label className="min-w-0 flex-1 text-sm">Model size
              <select className="input mt-1 block min-h-11 w-full" aria-label="Model size" value={variant} disabled={disabled}
                ref={node => {
                  if (node && focusVariant.current === family.id) {
                    focusVariant.current = null
                    node.focus({ preventScroll: true })
                  }
                }}
                onChange={event => setVariants(previous => ({ ...previous, [family.id]: event.target.value }))}>
                <option value="">Choose a variant</option>
                {family.targets.map(target => <option key={target.resource} value={target.resource} disabled={!target.checkpoint_supported}>
                  {sizeNames[identityOf(target)!.scale]} ({identityOf(target)!.scale}){!target.checkpoint_supported ? ' - unavailable' : ''}
                </option>)}
              </select>
            </label>
            <button type="button" aria-label={`Confirm ${family.name}`} aria-pressed={confirmed}
              title={confirmed ? 'Selected' : valid ? 'Confirm model and variant' : 'Choose a variant first'}
              disabled={disabled || !valid}
              onClick={() => { if (!disabled && valid) onSelect(variant) }}
              className={['h-11 w-11 shrink-0 justify-center p-0 motion-safe:transition-all motion-safe:duration-200 motion-safe:active:scale-95',
                confirmed ? 'btn bg-emerald-700 text-white hover:bg-emerald-600' : valid ? 'btn-primary' : 'btn-secondary disabled:opacity-40'].join(' ')}>
              <span className={`motion-safe:transition-transform motion-safe:duration-200 ${confirmed ? 'scale-100' : 'scale-90'}`}><IcoCheck /></span>
            </button>
          </div>}
        </FamilyCard>
      })}
    </div>
    {!loading && !visible.length && <p className="text-sm text-gray-400">No models match the current filters.</p>}
    {catalog?.category !== category && <p role="status" className="text-xs text-gray-400">Loading annotation model catalog...</p>}
    {catalog?.category === category && catalog.failed &&
      <p className="text-xs text-gray-400">The annotation model catalog is unavailable. Training choices are still listed from current capabilities.</p>}
  </section>
}
