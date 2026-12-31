import { useState, useEffect, useMemo } from 'react'
import ModalShell from './ModalShell'
import { useStore } from '../../store'
import { api } from '../../api/client'
import type { Settings, SettingsSchemaResponse, SettingFieldSchema } from '../../types'

interface SettingsDialogProps {
  onClose: () => void
  anchorRect?: { left: number; top: number; width: number; height: number } | null
  anchorAlign?: 'center' | 'right'
}

export default function SettingsDialog({
  onClose,
  anchorRect = null,
  anchorAlign = 'center',
}: SettingsDialogProps) {
  const storeSettings = useStore((s) => s.settings)
  const setSettings = useStore((s) => s.setSettings)
  const addToast = useStore((s) => s.addToast)
  const aiConfig = useStore((s) => s.aiConfig)
  /** CTk parity: connected-components only when current image has a mask file. */
  const hasMask = useStore((s) => s.currentImageDetail?.has_mask ?? false)

  const [tab, setTab] = useState<'mask' | 'ai'>('mask')
  const [draft, setDraft] = useState<Settings>(storeSettings)
  const [saving, setSaving] = useState(false)
  const [schema, setSchema] = useState<SettingsSchemaResponse | null>(null)
  const [schemaErr, setSchemaErr] = useState<string | null>(null)
  const [showAdvancedAi, setShowAdvancedAi] = useState(false)

  useEffect(() => {
    setDraft(storeSettings)
  }, [storeSettings])

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const s = await api.getSettingsSchema()
        if (cancelled) return
        setSchema(s)
        setSchemaErr(null)
      } catch (err: unknown) {
        if (cancelled) return
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load settings schema'
        setSchema(null)
        setSchemaErr(msg)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!hasMask) {
      setDraft((d) => ({
        ...d,
        mask: { ...d.mask, use_connected_components: false },
      }))
    }
  }, [hasMask])

  const handleSave = async () => {
    setSaving(true)
    try {
      const toSave: Settings = {
        ...draft,
        mask: {
          ...draft.mask,
          use_connected_components: hasMask ? draft.mask.use_connected_components : false,
        },
      }
      await setSettings(toSave)
      addToast('Settings saved', 'success', 2000)
      onClose()
    } finally {
      setSaving(false)
    }
  }

  const updateMask = (patch: Partial<Settings['mask']>) => {
    setDraft((d) => ({ ...d, mask: { ...d.mask, ...patch } }))
  }

  const updateAi = (patch: Partial<Settings['ai']>) => {
    setDraft((d) => ({ ...d, ai: { ...d.ai, ...patch } }))
  }

  const aiFields: SettingFieldSchema[] = useMemo(() => {
    const g = schema?.groups?.find((x) => x.group === 'ai')
    return g?.fields ?? []
  }, [schema])

  const visibleAiFields: SettingFieldSchema[] = useMemo(() => {
    const model = aiConfig?.model ?? ''
    const m = model.toLowerCase()
    if (!model) return []

    const isHfObjectDetector = m.includes('yolos') || m.includes('d-fine') || m.includes('dfine') || m.includes('deim')
    const isYolo = m.includes('yolo') && !isHfObjectDetector
    const isDetr = m.includes('detr')
    const isSam = m.includes('sam')
    const isRcnn = m.includes('rcnn') || m.includes('r-cnn')
    const isMaskRcnn = m.includes('mask r-cnn') || m.includes('mask rcnn')
    const isSegmentation = m.includes('segmentation')
    const isClipSeg = m.includes('clipseg')
    const isSegGpt = m.includes('seggpt')
    const isHfSemanticSegmentation =
      m.includes('segformer')
      || isClipSeg
      || isSegGpt
      || (m.includes('mask2former') && !m.includes('instance'))
      || (m.includes('oneformer') && !m.includes('instance'))
    const isHfInstanceSegmentation = m.includes('mask2former instance') || m.includes('oneformer instance')

    const allowCommon = new Set<string>()
    const allowModelParamsBasic = new Set<string>()
    const allowModelParamsAdvanced = new Set<string>()

    // Common knobs only for detector-style models.
    if (isHfObjectDetector) {
      allowCommon.add('min_area')
      allowCommon.add('confidence')
      allowModelParamsBasic.add('max_detections')
    } else if (isYolo) {
      allowCommon.add('min_area')
      allowCommon.add('confidence')
      allowCommon.add('iou_threshold')
      allowModelParamsBasic.add('max_det')
      allowModelParamsBasic.add('agnostic_nms')
    } else if (isDetr) {
      allowCommon.add('min_area')
      allowCommon.add('confidence')
      allowModelParamsBasic.add('max_detections')
      if (isSegmentation) {
        allowModelParamsBasic.add('max_input_size')
        allowModelParamsBasic.add('mask_threshold')
        allowModelParamsAdvanced.add('overlap_mask_area_threshold')
        allowModelParamsAdvanced.add('fallback_to_cpu_on_oom')
      } else {
        allowModelParamsAdvanced.add('use_focal_loss')
      }
      // IoU NMS isn't used by RF-DETR runner; keep UI minimal.
    } else if (isHfInstanceSegmentation) {
      allowCommon.add('min_area')
      allowCommon.add('confidence')
      allowModelParamsBasic.add('max_detections')
      allowModelParamsBasic.add('max_input_size')
      allowModelParamsBasic.add('mask_threshold')
      allowModelParamsAdvanced.add('overlap_mask_area_threshold')
    } else if (isHfSemanticSegmentation) {
      allowCommon.add('min_area')
      if (isClipSeg) {
        allowModelParamsBasic.add('mask_threshold')
        allowModelParamsBasic.add('max_detections')
      } else if (isSegGpt) {
        allowModelParamsBasic.add('num_labels')
      } else {
        allowModelParamsBasic.add('max_input_size')
        allowModelParamsBasic.add('max_classes')
      }
    } else if (isSam) {
      // SAM is mask-first: surface SAM quality/sampling knobs instead of generic conf/iou.
      allowCommon.add('min_area')
      allowModelParamsBasic.add('pred_iou_thresh')
      allowModelParamsBasic.add('stability_score_thresh')
      allowModelParamsBasic.add('points_per_side')
      allowModelParamsBasic.add('points_per_batch')
      allowModelParamsBasic.add('box_nms_thresh')

      // Advanced SAM knobs (cropping + cleanup)
      ;[
        'crop_n_layers',
        'crop_nms_thresh',
        'crop_overlap_ratio',
        'crop_n_points_downscale_factor',
        'min_mask_region_area',
        'mask_threshold',
        'use_m2m',
        'max_hole_area',
        'max_sprinkle_area',
        'stability_score_offset',
      ].forEach((k) => allowModelParamsAdvanced.add(k))
    } else if (isRcnn) {
      allowCommon.add('min_area')
      allowCommon.add('confidence')
      // Expose mask threshold only for mask models.
      if (isMaskRcnn) allowModelParamsBasic.add('mask_threshold')
      // Advanced torchvision knobs (if ever supported); keep hidden by default.
      ;[
        'box_score_thresh',
        'box_nms_thresh',
        'box_detections_per_img',
        'rpn_post_nms_top_n_test',
        'rpn_nms_thresh',
        'rpn_score_thresh',
      ].forEach((k) => allowModelParamsAdvanced.add(k))
    } else {
      // Fallback: keep the existing common fields.
      allowCommon.add('min_area')
      allowCommon.add('confidence')
      allowCommon.add('iou_threshold')
    }

    return aiFields.filter((f) => {
      if (allowCommon.has(f.key)) return true
      if (!f.key.startsWith('model_params.')) return false
      const k = f.key.slice('model_params.'.length)
      if (allowModelParamsBasic.has(k)) return true
      if (showAdvancedAi && allowModelParamsAdvanced.has(k)) return true
      // If we don't know this key for the selected model, hide it by default.
      return false
    })
  }, [aiFields, aiConfig?.model, showAdvancedAi])

  const setAiFieldValue = (fieldKey: string, raw: string | boolean) => {
    if (fieldKey === 'min_area') return updateAi({ min_area: typeof raw === 'boolean' ? 0 : parseInt(String(raw), 10) || 0 })
    if (fieldKey === 'confidence') return updateAi({ confidence: typeof raw === 'boolean' ? 0 : parseFloat(String(raw)) || 0 })
    if (fieldKey === 'iou_threshold') return updateAi({ iou_threshold: typeof raw === 'boolean' ? 0 : parseFloat(String(raw)) || 0 })

    if (fieldKey.startsWith('model_params.')) {
      const k = fieldKey.slice('model_params.'.length)
      setDraft((d) => ({
        ...d,
        ai: {
          ...d.ai,
          model_params: { ...(d.ai.model_params ?? {}), [k]: raw },
        },
      }))
    }
  }

  const getAiFieldValue = (fieldKey: string): unknown => {
    if (fieldKey === 'min_area') return draft.ai.min_area
    if (fieldKey === 'confidence') return draft.ai.confidence
    if (fieldKey === 'iou_threshold') return draft.ai.iou_threshold
    if (fieldKey.startsWith('model_params.')) {
      const k = fieldKey.slice('model_params.'.length)
      return (draft.ai.model_params ?? {})[k]
    }
    return undefined
  }

  return (
    <ModalShell
      title="Settings"
      onClose={onClose}
      widthClass="w-[min(350px,95vw)]"
      anchorRect={anchorRect}
      anchorAlign={anchorAlign}
      footer={
        <>
          <button type="button" className="btn-secondary" onClick={onClose} disabled={saving}>
            Cancel
          </button>
          <button type="button" className="btn-primary" onClick={() => void handleSave()} disabled={saving}>
            {saving ? 'Saving…' : 'Save'}
          </button>
        </>
      }
    >
      <div className="flex gap-1 mb-4 border-b border-gray-700 pb-2">
        {(['mask', 'ai'] as const).map((t) => (
          <button
            key={t}
            type="button"
            className={`px-3 py-1.5 rounded text-sm capitalize ${
              tab === t ? 'bg-blue-600 text-white' : 'text-gray-400 hover:bg-gray-700/60'
            }`}
            onClick={() => setTab(t)}
          >
            {t === 'mask' ? 'Mask' : 'AI'}
          </button>
        ))}
      </div>

      {tab === 'mask' && (
        <div className="space-y-3 text-sm">
          {!hasMask && (
            <p className="text-xs text-amber-400/90 bg-amber-950/40 border border-amber-800/50 rounded px-2 py-1.5">
              No mask file for the current image — connected-component options are disabled.
            </p>
          )}
          <Field
            label="Polygon detail"
            hint="0 = exact contour; higher values simplify more."
            type="number"
            step="0.1"
            value={draft.mask.polygon_detail}
            onChange={(v) => updateMask({ polygon_detail: parseFloat(v) || 0 })}
          />
          <Field
            label="Polygon min area (px²)"
            type="number"
            value={draft.mask.polygon_min_area}
            onChange={(v) => updateMask({ polygon_min_area: parseInt(v, 10) || 0 })}
          />
          <label className={`flex items-center gap-2 ${hasMask ? 'cursor-pointer' : 'cursor-not-allowed opacity-50'}`}>
            <input
              type="checkbox"
              checked={draft.mask.use_connected_components && hasMask}
              onChange={(e) => updateMask({ use_connected_components: e.target.checked })}
              className="rounded border-gray-600"
              disabled={!hasMask}
            />
            <span>Connected components (split mask regions)</span>
          </label>
          <div>
            <span className="label-text">Connectivity</span>
            <select
              className="input mt-1"
              value={draft.mask.connectivity}
              onChange={(e) => updateMask({ connectivity: parseInt(e.target.value, 10) })}
              disabled={!hasMask || !draft.mask.use_connected_components}
            >
              {[4, 8, 12, 24, 80].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </div>
          <Field
            label="Min component area (px)"
            type="number"
            value={draft.mask.min_area_px}
            onChange={(v) => updateMask({ min_area_px: parseInt(v, 10) || 0 })}
            disabled={!hasMask || !draft.mask.use_connected_components}
          />
          <Field
            label="Gap closing"
            type="number"
            value={draft.mask.gap_closing}
            onChange={(v) => updateMask({ gap_closing: parseInt(v, 10) || 0 })}
          />
        </div>
      )}

      {tab === 'ai' && (
        <div className="space-y-3 text-sm">
          {!aiConfig?.model && (
            <p className="text-xs text-amber-400/90 bg-amber-950/40 border border-amber-800/50 rounded px-2 py-1.5">
              No AI model selected. Open <strong>AI&nbsp;Model</strong> in the toolbar to choose a model, then come back here to
              adjust its settings (CTk parity).
            </p>
          )}

          {schemaErr && (
            <p className="text-xs text-red-300/90 bg-red-950/40 border border-red-800/50 rounded px-2 py-1.5">
              {schemaErr}
            </p>
          )}

          {aiConfig?.model && (
            <label className="flex items-center gap-2 text-xs text-gray-300 select-none">
              <input
                type="checkbox"
                className="rounded border-gray-600"
                checked={showAdvancedAi}
                onChange={(e) => setShowAdvancedAi(e.target.checked)}
              />
              <span>Show advanced model parameters</span>
            </label>
          )}

          {visibleAiFields.map((f) => (
            <SchemaField
              key={f.key}
              field={f}
              value={getAiFieldValue(f.key)}
              onChange={(v) => setAiFieldValue(f.key, v)}
            />
          ))}

          <p className="text-xs text-gray-500">
            These values are applied on the server when loading models and running inference.
          </p>
        </div>
      )}
    </ModalShell>
  )
}

function SchemaField({
  field,
  value,
  onChange,
}: {
  field: SettingFieldSchema
  value: unknown
  onChange: (v: string | boolean) => void
}) {
  const label = field.label || field.key
  const desc = field.description ?? undefined

  if (field.type === 'bool') {
    const checked = Boolean(value ?? field.default)
    return (
      <div>
        <label className="flex items-center gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => onChange(e.target.checked)}
            className="rounded border-gray-600"
          />
          <span>{label}</span>
        </label>
        {desc && <p className="text-xs text-gray-500 mt-1">{desc}</p>}
      </div>
    )
  }

  if (field.type === 'enum' && field.options && field.options.length) {
    const v = String(value ?? field.default ?? '')
    return (
      <div>
        <span className="label-text">{label}</span>
        {desc && <p className="text-xs text-gray-500 mt-0.5">{desc}</p>}
        <select className="input mt-1" value={v} onChange={(e) => onChange(e.target.value)}>
          {field.options.map((opt) => (
            <option key={String(opt)} value={String(opt)}>
              {String(opt)}
            </option>
          ))}
        </select>
      </div>
    )
  }

  // int/float/str → numeric/text input
  const numeric = field.type === 'int' || field.type === 'float'
  const raw = value ?? field.default ?? ''
  const strVal = raw === null || raw === undefined ? '' : String(raw)
  const min = field.min != null ? String(field.min) : undefined
  const max = field.max != null ? String(field.max) : undefined
  const step = field.type === 'int' ? '1' : numeric ? '0.01' : undefined

  return (
    <div>
      <span className="label-text">{label}</span>
      {desc && <p className="text-xs text-gray-500 mt-0.5">{desc}</p>}
      <input
        type={numeric ? 'number' : 'text'}
        step={step}
        min={min}
        max={max}
        className="input mt-1 font-mono text-xs"
        value={strVal}
        onChange={(e) => onChange(e.target.value)}
      />
    </div>
  )
}

function Field({
  label,
  hint,
  type,
  value,
  onChange,
  step,
  min,
  max,
  disabled,
}: {
  label: string
  hint?: string
  type: string
  value: number
  onChange: (v: string) => void
  step?: string
  min?: string
  max?: string
  disabled?: boolean
}) {
  return (
    <div>
      <span className="label-text">{label}</span>
      {hint && <p className="text-xs text-gray-500 mt-0.5">{hint}</p>}
      <input
        type={type}
        step={step}
        min={min}
        max={max}
        className="input mt-1 font-mono text-xs"
        value={Number.isFinite(value) ? value : 0}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
      />
    </div>
  )
}
