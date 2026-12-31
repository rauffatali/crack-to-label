import { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { captureCanvas, useStore } from '../../store'
import { api, isStaleAIPredictionError } from '../../api/client'
import type { PredictResponse, SAMPromptData } from '../../types'
import { formatExportLabel } from '../../lib/exportFormatLabels'
import LabelingProtocolDialog from '../dialogs/LabelingProtocolDialog'
import { IcoHelp, IcoInfo } from '../icons/Icons'

const MIXED_SELECTION_LABEL = '__mixed-selection-label__'
const MIXED_SELECTION_VALUE = '__mixed-selection-value__'

const SEVERITY_OPTIONS = ['unknown', 'low', 'medium', 'high']
const VISIBILITY_OPTIONS = ['unknown', 'clear', 'partial', 'occluded']
const CONFIDENCE_OPTIONS = ['unknown', 'low', 'medium', 'high']
const REPAIR_CONDITION_OPTIONS = ['unknown', 'intact', 'deteriorated', 'failed']

function safeModelId(value: unknown): string | null {
  const text = String(value ?? '').trim().replace(/\\/g, '/').split('/').pop() ?? ''
  return text ? `model:${text.slice(0, 160)}` : null
}

function isRepairClass(label: unknown): boolean {
  const text = String(label ?? '').trim()
  return text === 'repair.patch' || text === 'repair.sealed'
}

function isSealRepairClass(label: unknown): boolean {
  return String(label ?? '').trim() === 'repair.sealed'
}

export default function RightPanel() {
  const labels = useStore((s) => s.labels)
  const defaultDrawLabel = useStore((s) => s.defaultDrawLabel)
  const defaultDrawSeverity = useStore((s) => s.defaultDrawSeverity)
  const defaultDrawVisibility = useStore((s) => s.defaultDrawVisibility)
  const defaultDrawConfidence = useStore((s) => s.defaultDrawConfidence)
  const setDefaultDrawLabel = useStore((s) => s.setDefaultDrawLabel)
  const assignLabelToSelected = useStore((s) => s.assignLabelToSelected)
  const assignSeverityToSelected = useStore((s) => s.assignSeverityToSelected)
  const assignVisibilityToSelected = useStore((s) => s.assignVisibilityToSelected)
  const assignConfidenceToSelected = useStore((s) => s.assignConfidenceToSelected)
  const assignRepairConditionToSelected = useStore((s) => s.assignRepairConditionToSelected)
  const assignCrackTypeToSelected = useStore((s) => s.assignCrackTypeToSelected)
  const assignNeedsReviewToSelected = useStore((s) => s.assignNeedsReviewToSelected)
  const assignReviewStatusToSelected = useStore((s) => s.assignReviewStatusToSelected)
  const assignCandidateClassesToSelected = useStore((s) => s.assignCandidateClassesToSelected)
  const assignInstanceIdToSelected = useStore((s) => s.assignInstanceIdToSelected)
  const renameInstanceId = useStore((s) => s.renameInstanceId)
  const selectInstance = useStore((s) => s.selectInstance)
  const instanceDrawMode = useStore((s) => s.instanceDrawMode)
  const forcedInstanceId = useStore((s) => s.forcedInstanceId)
  const setInstanceDrawAuto = useStore((s) => s.setInstanceDrawAuto)
  const useSelectedInstanceForDraw = useStore((s) => s.useSelectedInstanceForDraw)
  const startNewInstanceForDraw = useStore((s) => s.startNewInstanceForDraw)
  const generateBoxesFromInstances = useStore((s) => s.generateBoxesFromInstances)
  const pushHistory = useStore((s) => s.pushHistory)
  const markDirty = useStore((s) => s.markDirty)
  const addToast = useStore((s) => s.addToast)
  const selectedExportFormats = useStore((s) => s.selectedExportFormats)
  const setSelectedExportFormats = useStore((s) => s.setSelectedExportFormats)
  const saveSeverityAnnotations = useStore((s) => s.saveSeverityAnnotations)
  const setSaveSeverityAnnotations = useStore((s) => s.setSaveSeverityAnnotations)
  const aiStatus = useStore((s) => s.aiStatus)
  const currentImageId = useStore((s) => s.currentImageId)
  const datasetVersion = useStore((s) => s.datasetVersion)
  const runningPrediction = useStore((s) => s.runningPrediction)
  const boxes = useStore((s) => s.boxes)
  const addBox = useStore((s) => s.addBox)
  const addPolygon = useStore((s) => s.addPolygon)
  const clearSamPromptPoints = useStore((s) => s.clearSamPromptPoints)
  const beginSamPolygonEdit = useStore((s) => s.beginSamPolygonEdit)
  const samEditTargetPolygonId = useStore((s) => s.samEditTargetPolygonId)
  const polygons = useStore((s) => s.polygons)
  const savingOrLoading = useStore((s) => s.savingAnnotations || s.loadingAnnotations || s.loadingImage)
  const emptyConfirmation = useStore((s) => s.emptyConfirmation)

  const selectedBoxes = useMemo(() => boxes.filter((b) => b.selected), [boxes])
  const selectedPolygons = useMemo(() => polygons.filter((p) => p.selected), [polygons])
  const selectedCount = selectedBoxes.length > 0 || selectedPolygons.length > 0
  const canEditQualityAttributes = selectedCount
  const selectionLabelValue = useMemo(() => {
    if (!selectedCount) return ''
    const selectedLabels = new Set([
      ...selectedBoxes.map((b) => b.label ?? ''),
      ...selectedPolygons.map((p) => p.label ?? ''),
    ])
    if (selectedLabels.size === 1) return selectedLabels.values().next().value ?? ''
    return MIXED_SELECTION_LABEL
  }, [selectedBoxes, selectedPolygons, selectedCount])
  const labelSelectValue = selectedCount ? selectionLabelValue : defaultDrawLabel
  const resolveSelectionValue = useCallback(
    (
      getter: (boxOrPoly: { severity?: string; visibility?: string; confidence?: string }) => string,
      fallback: string,
    ) => {
      if (!selectedCount) return fallback
      const selectedValues = new Set<string>([
        ...selectedBoxes.map((b) => getter(b)),
        ...selectedPolygons.map((p) => getter(p)),
      ])
      return selectedValues.size === 1 ? (selectedValues.values().next().value ?? fallback) : MIXED_SELECTION_VALUE
    },
    [selectedBoxes, selectedPolygons, selectedCount],
  )
  const severitySelectValue = useMemo(
    () =>
      resolveSelectionValue(
        (item) => String(item.severity ?? 'unknown'),
        defaultDrawSeverity || 'unknown',
      ),
    [resolveSelectionValue, defaultDrawSeverity],
  )
  const visibilitySelectValue = useMemo(
    () =>
      resolveSelectionValue(
        (item) => String(item.visibility ?? 'unknown'),
        defaultDrawVisibility || 'unknown',
      ),
    [resolveSelectionValue, defaultDrawVisibility],
  )
  const confidenceSelectValue = useMemo(
    () =>
      resolveSelectionValue(
        (item) => String(item.confidence ?? 'unknown'),
        defaultDrawConfidence || 'unknown',
      ),
    [resolveSelectionValue, defaultDrawConfidence],
  )
  const selectedRepairAnnotations = useMemo(
    () => [
      ...selectedBoxes.filter((b) => isRepairClass(b.label)),
      ...selectedPolygons.filter((p) => isRepairClass(p.label)),
    ],
    [selectedBoxes, selectedPolygons],
  )
  const selectedSealAnnotations = useMemo(
    () => [
      ...selectedBoxes.filter((b) => isSealRepairClass(b.label)),
      ...selectedPolygons.filter((p) => isSealRepairClass(p.label)),
    ],
    [selectedBoxes, selectedPolygons],
  )
  const canEditRepairCondition = selectedRepairAnnotations.length > 0
  const canEditCrackType = selectedSealAnnotations.length > 0
  const repairConditionSelectValue = useMemo(() => {
    if (!selectedRepairAnnotations.length) return 'unknown'
    const values = new Set(selectedRepairAnnotations.map((item) => String(item.repair_condition ?? 'unknown')))
    return values.size === 1 ? (values.values().next().value ?? 'unknown') : MIXED_SELECTION_VALUE
  }, [selectedRepairAnnotations])
  const crackTypeOptions = useMemo(
    () => ['unknown', ...labels.filter((l) => l.startsWith('crack.')).sort((a, b) => a.localeCompare(b))],
    [labels],
  )
  const crackTypeSelectValue = useMemo(() => {
    if (!selectedSealAnnotations.length) return 'unknown'
    const values = new Set(selectedSealAnnotations.map((item) => String(item.crack_type ?? 'unknown')))
    return values.size === 1 ? (values.values().next().value ?? 'unknown') : MIXED_SELECTION_VALUE
  }, [selectedSealAnnotations])
  const selectedReviewStatusValue = useMemo(() => {
    if (!selectedCount) return 'not_reviewed'
    const statuses = new Set<string>([
      ...selectedBoxes.map((b) => String(b.review_status ?? 'not_reviewed')),
      ...selectedPolygons.map((p) => String(p.review_status ?? 'not_reviewed')),
    ])
    if (statuses.size === 1) return statuses.values().next().value ?? 'not_reviewed'
    return MIXED_SELECTION_VALUE
  }, [selectedCount, selectedBoxes, selectedPolygons])
  const reviewNeedsValue = useMemo(() => {
    if (!selectedCount) return false
    const values = new Set<boolean>([
      ...selectedBoxes.map((b) => Boolean(b.needs_review)),
      ...selectedPolygons.map((p) => Boolean(p.needs_review)),
    ])
    if (values.size === 1) return values.values().next().value ?? false
    return null
  }, [selectedCount, selectedBoxes, selectedPolygons])
  const annotationReviewStatus = !selectedCount ? 'No annotation selected'
    : reviewNeedsValue === null || selectedReviewStatusValue === MIXED_SELECTION_VALUE ? 'Mixed review states'
      : reviewNeedsValue ? 'Quality review pending'
        : selectedReviewStatusValue === 'reviewed' ? 'Quality review complete' : 'No review requested'
  const candidateSelection = useMemo(() => {
    if (!selectedCount) return { value: [] as string[], mixed: false }
    const key = (v: string[]) => [...new Set(v)].sort((a, b) => a.localeCompare(b)).join('|')
    const keys = new Set<string>([
      ...selectedBoxes.map((b) => key(b.candidate_classes ?? [])),
      ...selectedPolygons.map((p) => key(p.candidate_classes ?? [])),
    ])
    if (keys.size !== 1) return { value: [] as string[], mixed: true }
    const source = selectedBoxes.find((b) => b.selected)?.candidate_classes
      ?? selectedPolygons.find((p) => p.selected)?.candidate_classes
      ?? []
    return { value: [...new Set(source || [])], mixed: false }
  }, [selectedCount, selectedBoxes, selectedPolygons])
  const selectedInstanceIds = useMemo(() => {
    const ids = new Set<number>()
    selectedBoxes.forEach((b) => {
      const id = Number(b.instance_id ?? 0)
      if (Number.isFinite(id) && id > 0) ids.add(Math.trunc(id))
    })
    selectedPolygons.forEach((p) => {
      const id = Number(p.instance_id ?? 0)
      if (Number.isFinite(id) && id > 0) ids.add(Math.trunc(id))
    })
    return ids
  }, [selectedBoxes, selectedPolygons])
  const selectedSingleInstanceId = selectedInstanceIds.size === 1 ? Array.from(selectedInstanceIds)[0] : null
  const selectedAnnotationCount = selectedBoxes.length + selectedPolygons.length
  const canSmartEditSelectedPolygon =
    selectedBoxes.length === 0
    && selectedPolygons.length === 1
    && Boolean(
      aiStatus?.loaded
      && (aiStatus.supports_interactive_prompt
        || aiStatus.supports_point_prompt
        || aiStatus.supports_prompt),
    )
  const allInstanceIds = useMemo(() => {
    const ids = new Set<number>()
    boxes.forEach((b) => {
      const id = Number(b.instance_id ?? 0)
      if (Number.isFinite(id) && id > 0) ids.add(Math.trunc(id))
    })
    polygons.forEach((p) => {
      const id = Number(p.instance_id ?? 0)
      if (Number.isFinite(id) && id > 0) ids.add(Math.trunc(id))
    })
    return ids
  }, [boxes, polygons])
  const nextFreeInstanceId = useMemo(
    () => Math.max(0, ...Array.from(allInstanceIds)) + 1,
    [allInstanceIds],
  )
  const selectedSourceMemberCount = useMemo(() => {
    if (!selectedSingleInstanceId) return 0
    return boxes.filter((b) => Number(b.instance_id) === selectedSingleInstanceId).length
      + polygons.filter((p) => Number(p.instance_id) === selectedSingleInstanceId).length
  }, [boxes, polygons, selectedSingleInstanceId])
  const effectiveActiveInstanceId = useMemo(() => {
    const forced = Number(forcedInstanceId ?? 0)
    if ((instanceDrawMode === 'new' || instanceDrawMode === 'selected') && forced > 0) return Math.trunc(forced)
    if (instanceDrawMode === 'auto') return selectedSingleInstanceId
    return selectedSingleInstanceId ?? (forced > 0 ? Math.trunc(forced) : null)
  }, [forcedInstanceId, instanceDrawMode, selectedSingleInstanceId])

  const [promptText, setPromptText] = useState('')
  const [instanceEditScope, setInstanceEditScope] = useState<'whole' | 'selected'>('selected')
  const [instanceTargetText, setInstanceTargetText] = useState('')
  const [useMaskPrompt, setUseMaskPrompt] = useState(false)
  const [samBoxPromptSigns, setSamBoxPromptSigns] = useState<Record<string, 1 | 0>>({})
  const [showAIInfo, setShowAIInfo] = useState(false)
  const [showProtocolGuidance, setShowProtocolGuidance] = useState(false)
  const aiInfoBtnRef = useRef<HTMLButtonElement | null>(null)
  const aiInfoPopRef = useRef<HTMLDivElement | null>(null)
  const [aiInfoAnchor, setAiInfoAnchor] = useState<{ left: number; top: number; width: number; height: number } | null>(
    null,
  )

  const modelName = aiStatus?.model ?? ''
  const modelNameLc = modelName.toLowerCase()
  const isLoaded = Boolean(aiStatus?.loaded)
  const promptFamily = aiStatus?.prompt_family ?? (aiStatus?.supports_prompt ? 'sam' : 'none')
  const isSamSelected = promptFamily === 'sam'
  const isYoloESelected = promptFamily === 'yoloe'
  const isClipSegSelected = promptFamily === 'clipseg'
  const isSegGptSelected = promptFamily === 'seggpt'
  const isSam3 = isSamSelected && (modelNameLc.includes('sam 3') || modelNameLc.includes('sam3'))
  const isSam1Or2 = isSamSelected && !isSam3
  const supportsBoxPrompt = aiStatus?.supports_box_prompt ?? Boolean(aiStatus?.supports_prompt)
  const supportsPointPrompt = aiStatus?.supports_point_prompt ?? isSamSelected
  const supportsTextPrompt = aiStatus?.supports_text_prompt ?? (!isSamSelected || isSam3)
  const supportsMaskPrompt = aiStatus?.supports_mask_prompt ?? (isSamSelected && !isSam3)

  const infoModelText = isLoaded ? (aiStatus?.model ?? '-') : '-'
  const infoBoxPromptText = !isLoaded ? '-' : supportsBoxPrompt ? 'supported' : 'not supported'
  const infoPointPromptText = !isLoaded ? '-' : supportsPointPrompt ? 'supported' : 'not supported'
  const infoTextPromptText = !isLoaded ? '-' : supportsTextPrompt ? 'supported' : 'not supported'
  const infoMaskPromptText = !isLoaded ? '-' : supportsMaskPrompt ? 'supported' : 'not supported'

  useEffect(() => {
    if (selectedSingleInstanceId) {
      setInstanceEditScope('whole')
      setInstanceTargetText(String(selectedSingleInstanceId))
    } else {
      setInstanceEditScope('selected')
      setInstanceTargetText('')
    }
  }, [selectedSingleInstanceId])

  const parsedInstanceTarget = useMemo(() => {
    const value = Number(instanceTargetText)
    if (!Number.isFinite(value) || value <= 0 || !Number.isInteger(value)) return null
    return value
  }, [instanceTargetText])
  const targetMergesExistingInstance = Boolean(
    parsedInstanceTarget
      && allInstanceIds.has(parsedInstanceTarget)
      && parsedInstanceTarget !== selectedSingleInstanceId,
  )
  const selectedOnlySplitsInstance = Boolean(
    instanceEditScope === 'selected'
      && selectedSingleInstanceId
      && selectedAnnotationCount < selectedSourceMemberCount,
  )

  useEffect(() => {
    if (isSam1Or2 && promptText) {
      setPromptText('')
    }
  }, [isSam1Or2, promptText])

  useEffect(() => {
    setSamBoxPromptSigns((prev) => {
      const next: Record<string, 1 | 0> = {}
      for (const box of selectedBoxes) {
        next[box.id] = prev[box.id] ?? 1
      }
      return next
    })
  }, [selectedBoxes])

  const refreshAiInfoAnchor = useCallback(() => {
    const el = aiInfoBtnRef.current
    if (!el) return
    const r = el.getBoundingClientRect()
    setAiInfoAnchor({ left: r.left, top: r.top, width: r.width, height: r.height })
  }, [])

  useEffect(() => {
    if (!showAIInfo) return
    refreshAiInfoAnchor()

    const onMouseDown = (e: MouseEvent) => {
      const t = e.target as Node | null
      if (!t) return
      if (aiInfoBtnRef.current?.contains(t)) return
      if (aiInfoPopRef.current?.contains(t)) return
      setShowAIInfo(false)
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowAIInfo(false)
    }

    const onReflow = () => refreshAiInfoAnchor()

    document.addEventListener('mousedown', onMouseDown)
    document.addEventListener('keydown', onKeyDown)
    window.addEventListener('resize', onReflow)
    window.addEventListener('scroll', onReflow, true)
    return () => {
      document.removeEventListener('mousedown', onMouseDown)
      document.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('resize', onReflow)
      window.removeEventListener('scroll', onReflow, true)
    }
  }, [showAIInfo, refreshAiInfoAnchor])

  const aiInfoPos = useMemo(() => {
    if (!aiInfoAnchor) return null
    const margin = 8
    const maxW = Math.min(360, window.innerWidth - margin * 2)
    const left = Math.max(margin, Math.min(aiInfoAnchor.left + aiInfoAnchor.width - maxW, window.innerWidth - margin - maxW))
    const top = Math.min(window.innerHeight - margin, aiInfoAnchor.top + aiInfoAnchor.height + 6)
    return { left, top, width: maxW }
  }, [aiInfoAnchor])

  const applyPredictResult = useCallback(
    (result: PredictResponse) => {
      const modelId = safeModelId(result.provenance?.model)
      const modelVersion = result.provenance?.version_id ?? null
      const { labels, defaultDrawLabel } = useStore.getState()
      const drawClass = labels.filter(label => label === defaultDrawLabel).length === 1 ? defaultDrawLabel : ''
      const proposalLabel = (index: number) => result.labels?.[index]?.trim() || drawClass
      const classSource = (index: number) => result.labels?.[index]?.trim() ? undefined : drawClass ? 'default' : 'unassigned'

      result.boxes.forEach((box, i) => {
        addBox({
          x1: box[0],
          y1: box[1],
          x2: box[2],
          y2: box[3],
          label: proposalLabel(i),
          feedbackClass: classSource(i),
          score: result.scores[i],
          provenance: { origin: 'ai', ai_assisted: true, model_id: modelId, model_version: modelVersion, initial_score: Number.isFinite(result.scores?.[i]) ? result.scores[i] : null, human_modified: false, human_confirmed: false },
        }, result.proposal_ids?.[i])
      })

      const polygonLabelOffset = result.boxes.length
      result.polygons.forEach((pts, i) => {
        addPolygon({
          points: pts as [number, number][],
          label: proposalLabel(polygonLabelOffset + i),
          feedbackClass: classSource(polygonLabelOffset + i),
          provenance: { origin: 'ai', ai_assisted: true, model_id: modelId, model_version: modelVersion, initial_score: null, human_modified: false, human_confirmed: false },
        }, result.proposal_ids?.[polygonLabelOffset + i])
      })
    },
    [addBox, addPolygon],
  )

  const filterPredictResultByPrompt = useCallback((result: PredictResponse, prompt: string): PredictResponse => {
    const q = (prompt ?? '').toString().trim().toLowerCase()
    if (!q) return result

    const keepIdx: number[] = []
    for (let i = 0; i < result.labels.length; i++) {
      const lbl = (result.labels[i] ?? '').toString().toLowerCase()
      if (lbl.includes(q)) keepIdx.push(i)
    }

    const boxCount = result.boxes.length
    const polyCount = result.polygons.length
    const outBoxes: PredictResponse['boxes'] = []
    const outScores: PredictResponse['scores'] = []
    const outPolys: PredictResponse['polygons'] = []
    const outLabels: PredictResponse['labels'] = []

    for (const i of keepIdx) {
      if (i < boxCount) {
        outBoxes.push(result.boxes[i])
        outScores.push(result.scores?.[i] ?? 0)
        outLabels.push(result.labels[i])
      } else {
        const pi = i - boxCount
        if (pi >= 0 && pi < polyCount) {
          outPolys.push(result.polygons[pi])
          outLabels.push(result.labels[i])
        }
      }
    }

    return { ...result, boxes: outBoxes, scores: outScores, polygons: outPolys, labels: outLabels,
      proposal_ids: result.proposal_ids && keepIdx.map((i) => result.proposal_ids![i]) }
  }, [])

  const runPredict = useCallback(async () => {
    if (currentImageId === null) return
    if (!aiStatus?.loaded) {
      addToast('AI model is not loaded. Configure it first.', 'warning')
      return
    }

    const stack = useStore.getState().samPromptStack
    const txt = promptText.trim()
    const fallbackSam3Text =
      isSam3 && !txt
        ? (() => {
            const selectedLabels = selectedBoxes
              .map((b) => (b.label ?? '').trim())
              .filter((lbl) => lbl.length > 0)
            return selectedLabels[selectedLabels.length - 1] ?? ''
          })()
        : ''
    const effectiveTextPrompt = supportsTextPrompt ? (txt || fallbackSam3Text) : ''
    const hasBoxPrompt = supportsBoxPrompt && selectedBoxes.length > 0
    const hasPointPrompt = supportsPointPrompt && stack.length > 0
    const canMaskPrompt = supportsMaskPrompt
    const wantsMask = useMaskPrompt && canMaskPrompt
    if (stack.length > 0 && !supportsPointPrompt) {
      addToast('Point prompts are not supported by the selected model.', 'warning')
    }
    if (useMaskPrompt && !canMaskPrompt) {
      addToast('Mask prompt is not supported by the selected model.', 'warning')
    }
    if (wantsMask && selectedPolygons.length === 0) {
      addToast('Select a polygon first to use it as a mask prompt.', 'warning')
      return
    }

    if (isSamSelected && !isSam3 && effectiveTextPrompt && !hasBoxPrompt && !hasPointPrompt && !wantsMask) {
      addToast('SAM v1/v2 do not support text-only prompts. Select boxes, points, or a mask prompt.', 'warning')
      return
    }
    if (isClipSegSelected && !effectiveTextPrompt) {
      addToast('CLIPSeg requires a text prompt.', 'warning')
      return
    }
    if (isSegGptSelected && !wantsMask) {
      addToast('SegGPT requires a selected polygon mask prompt.', 'warning')
      return
    }

    const roundedBoxes = selectedBoxes.map((b) => [
      Math.round(Math.min(b.x1, b.x2)),
      Math.round(Math.min(b.y1, b.y2)),
      Math.round(Math.max(b.x1, b.x2)),
      Math.round(Math.max(b.y1, b.y2)),
    ] as [number, number, number, number])

    const roundedMaskPolygons = wantsMask
      ? selectedPolygons.map((poly) =>
          poly.points.map((pt) => [Math.round(pt[0]), Math.round(pt[1])] as [number, number]),
        )
      : []

    const boxPromptLabels = isSam3
      ? selectedBoxes.map((b) => (samBoxPromptSigns[b.id] ?? 1) as 1 | 0)
      : undefined

    let prompt: SAMPromptData | undefined
    if ((isSamSelected || isYoloESelected || isClipSegSelected || isSegGptSelected) && (hasBoxPrompt || hasPointPrompt || effectiveTextPrompt || wantsMask)) {
      if (isYoloESelected) {
        prompt = {
          boxes: roundedBoxes.length > 0 ? roundedBoxes : undefined,
          box_labels:
            roundedBoxes.length > 0
              ? selectedBoxes.map((b) => (b.label ? b.label : null))
              : undefined,
          text_prompt: effectiveTextPrompt || undefined,
        }
      } else if (isClipSegSelected) {
        prompt = {
          text_prompt: effectiveTextPrompt || undefined,
        }
      } else if (isSegGptSelected) {
        prompt = {
          mask_polygon:
            roundedMaskPolygons.length === 1
              ? roundedMaskPolygons[0]
              : undefined,
          mask_polygons:
            roundedMaskPolygons.length > 1
              ? roundedMaskPolygons
              : undefined,
        }
      } else {
        prompt = {
          boxes: roundedBoxes.length > 0 ? roundedBoxes : undefined,
          box_labels:
            roundedBoxes.length > 0
              ? selectedBoxes.map((b) => (b.label ? b.label : null))
              : undefined,
          box_prompt_labels:
            roundedBoxes.length > 0 && boxPromptLabels
              ? boxPromptLabels
              : undefined,
          text_prompt: effectiveTextPrompt || undefined,
          positive_points: stack
            .filter((p) => p.sign === 1)
            .map((p) => [Math.round(p.x), Math.round(p.y)] as [number, number]),
          negative_points: stack
            .filter((p) => p.sign === 0)
            .map((p) => [Math.round(p.x), Math.round(p.y)] as [number, number]),
          mask_polygon:
            roundedMaskPolygons.length === 1
              ? roundedMaskPolygons[0]
              : undefined,
          mask_polygons:
            roundedMaskPolygons.length > 1
              ? roundedMaskPolygons
            : undefined,
        }
      }
    } else if (promptFamily === 'none' && effectiveTextPrompt) {
      prompt = {
        text_prompt: effectiveTextPrompt,
      }
    }

    const baseline = useStore.getState()
    const before = captureCanvas(baseline.boxes, baseline.polygons)
    useStore.setState({ runningPrediction: true })
    try {
      const raw = await api.predict(currentImageId, prompt, {
        detectContext: { before, complete_search: !txt },
      })
      const current = useStore.getState()
      if (current.currentImageId !== currentImageId || current.datasetVersion !== datasetVersion) return
      if (JSON.stringify(captureCanvas(current.boxes, current.polygons)) !== JSON.stringify(before)
          || current.savingAnnotations) {
        addToast('Annotations changed during Detect. Your edits are still on the canvas. Run Detect again to add predictions.', 'warning')
        return
      }
      const isTraditionalModel = promptFamily === 'none'
      const filtered = isTraditionalModel && txt ? filterPredictResultByPrompt(raw, txt) : raw
      const rawCount = (raw.boxes?.length ?? 0) + (raw.polygons?.length ?? 0)
      const filteredCount = (filtered.boxes?.length ?? 0) + (filtered.polygons?.length ?? 0)
      const filteredOutAll = rawCount > 0 && filteredCount === 0

      if (filteredCount === 0 && prompt?.boxes?.length) {
        addToast('Predict complete: no detections. Prompt annotations were kept.', 'info', 3000)
        if (raw.feedback_warning) addToast(raw.feedback_warning, 'warning')
        return
      }

      pushHistory()
      if (prompt?.boxes?.length) {
        const promptIds = new Set(selectedBoxes.map(box => box.id))
        const savedIds = new Set(current.history[0]?.boxes.map(box => box.id))
        useStore.setState({
          boxes: current.boxes.filter(box => !promptIds.has(box.id) || (promptIds.size > 1 && savedIds.has(box.id))),
          dirtyAnnotations: true,
        })
      }
      applyPredictResult(filtered)
      if (filteredCount && current.emptyConfirmation) {
        addToast('New predictions cleared the empty-image confirmation.', 'info')
      }
      useStore.setState({
        detectCapture: raw.feedback_batch_id ? {
          imageId: currentImageId, datasetVersion, batchId: raw.feedback_batch_id,
          displayedIds: filtered.proposal_ids ?? [],
        } : undefined,
        emptyConfirmation: filteredCount ? undefined : current.emptyConfirmation,
      })
      pushHistory()
      if (filteredCount === 0) {
        if (filteredOutAll) addToast('Predict complete: no detections after filtering.', 'info', 3000)
        else addToast('Predict complete: no detections.', 'info', 3000)
      } else if (prompt?.text_prompt) addToast('Predict complete (text prompt).', 'success', 2500)
      else addToast('Predict complete.', 'success', 2500)
      if (raw.feedback_warning) addToast(raw.feedback_warning, 'warning')
      if (stack.length > 0) clearSamPromptPoints()
    } catch (err: unknown) {
      if (isStaleAIPredictionError(err)) return
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Prediction failed'
      addToast(msg, 'error')
    } finally {
      useStore.setState({ runningPrediction: false })
    }
  }, [
    currentImageId,
    datasetVersion,
    aiStatus,
    promptText,
    selectedBoxes,
    selectedPolygons,
    samBoxPromptSigns,
    useMaskPrompt,
    isSamSelected,
    isYoloESelected,
    isClipSegSelected,
    isSegGptSelected,
    isSam3,
    supportsBoxPrompt,
    supportsPointPrompt,
    supportsTextPrompt,
    supportsMaskPrompt,
    promptFamily,
    addToast,
    applyPredictResult,
    pushHistory,
    clearSamPromptPoints,
    filterPredictResultByPrompt,
  ])

  const confirmEmptyImage = async (checked: boolean) => {
    if (!checked || currentImageId === null) {
      useStore.setState({ emptyConfirmation: undefined })
      return
    }
    const requestId = crypto.randomUUID().replace(/-/g, '')
    const confirmedLabels = useStore.getState().labels
    useStore.setState({ emptyConfirmation: { imageId: currentImageId, datasetVersion, requestId } })
    try {
      const { revision } = await api.getAnnotationFeedback(currentImageId)
      const current = useStore.getState()
      if (current.emptyConfirmation?.requestId !== requestId) return
      if (!revision || current.datasetVersion !== datasetVersion || current.currentImageId !== currentImageId
          || current.labels !== confirmedLabels || current.boxes.length || current.polygons.length) {
        throw new Error('Empty image changed')
      }
      useStore.setState({ emptyConfirmation: { imageId: currentImageId, datasetVersion, requestId, revision } })
    } catch {
      if (useStore.getState().emptyConfirmation?.requestId !== requestId) return
      useStore.setState({ emptyConfirmation: undefined })
      addToast('The empty-image confirmation could not be verified. Check the image and confirm again.', 'warning')
    }
  }

  const [formats, setFormats] = useState<string[]>([])
  const [exporting, setExporting] = useState(false)
  const [jobId, setJobId] = useState<string | null>(null)
  const [jobMsg, setJobMsg] = useState('')
  const [jobCancellable, setJobCancellable] = useState(false)
  const lastExportFormatsRef = useRef<string[]>([])
  const metadataFormatKey = 'metadata_json'
  const selectedFormats = useMemo(() => new Set(selectedExportFormats), [selectedExportFormats])
  const annotationFormats = useMemo(
    () => selectedExportFormats.filter((format) => format !== metadataFormatKey),
    [selectedExportFormats],
  )
  const selectableFormats = useMemo(
    () => formats.filter((format) => format !== metadataFormatKey),
    [formats],
  )
  const selectedFormatLabels = useMemo(
    () => [...annotationFormats].map((format) => formatExportLabel(format)).sort((a, b) => a.localeCompare(b)),
    [annotationFormats],
  )
  const allSelectableSelected = useMemo(
    () => selectableFormats.length > 0 && selectableFormats.every((format) => selectedFormats.has(format)),
    [selectableFormats, selectedFormats],
  )

  useEffect(() => {
    void api.listExportFormats().then(setFormats).catch(() => {
      setFormats([
        'yolo_bbox',
        'yolo_seg',
        'coco',
        'voc',
        'mask_binary',
        'mask_multiclass',
        'mask_instance',
        'mask_rgb',
        'metadata_json',
      ])
    })
  }, [])

  const pollJob = useCallback(
    (id: string) => {
      const t = setInterval(async () => {
        try {
          const st = await api.getExportStatus(id)
          setJobMsg(st.message)
          setJobCancellable(Boolean(st.cancellable) && !st.done)
          if (st.done) {
            clearInterval(t)
            setExporting(false)
            setJobId(null)
            if (st.error === 'cancelled') {
              addToast(st.message || 'Export cancelled.', 'info', 4000)
            } else if (st.error) {
              addToast(st.message || 'Export finished with errors', 'warning', 6000)
            } else {
              const f = lastExportFormatsRef.current || []
              const hasCoco = f.includes('coco')
              const hasYolo = f.includes('yolo_bbox') || f.includes('yolo_seg') || f.includes('yolo')
              const hasMasks = f.some((x) => x.startsWith('mask_'))
              const hasMetadata = f.includes('metadata_json')
              const hasAnyPolygons = (polygons?.length || 0) > 0

              const locations: string[] = []
              if (hasYolo) locations.push('YOLO → output/bbox/yolo (+ output/mask/yolo if polygons)')
              if (hasCoco) locations.push(`COCO → output/${hasAnyPolygons ? 'instance' : 'bbox'}/coco`)
              if (hasMasks) locations.push('Masks → output/mask/<type>')
              if (hasMetadata) locations.push('Metadata → output/METADATA.json')

              addToast(
                (st.message || 'Export complete') + (locations.length ? ` (${locations.join(' · ')})` : ''),
                'success',
                6000,
              )
            }
          }
        } catch {
          clearInterval(t)
          setExporting(false)
          setJobId(null)
          setJobCancellable(false)
        }
      }, 400)
      return () => clearInterval(t)
    },
    [addToast],
  )

  useEffect(() => {
    if (!jobId) return
    const stop = pollJob(jobId)
    return stop
  }, [jobId, pollJob])

  const toggleFormat = (f: string) => {
    if (selectedFormats.has(f)) {
      setSelectedExportFormats(selectedExportFormats.filter((x) => x !== f))
    } else {
      setSelectedExportFormats([...selectedExportFormats, f])
    }
  }

  const selectAllFormats = () => {
    setSelectedExportFormats([...selectableFormats])
  }

  const runExport = async () => {
    const formatsToExport = [...annotationFormats, metadataFormatKey]
    if (formatsToExport.length === 0) {
      addToast('Select at least one export format.', 'warning')
      return
    }
    setExporting(true)
    setJobMsg('Starting…')
    lastExportFormatsRef.current = [...formatsToExport]
    try {
      const { job_id } = await api.syncExport(formatsToExport, saveSeverityAnnotations)
      setJobId(job_id)
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Export failed'
      addToast(msg, 'error')
      setExporting(false)
    }
  }

  return (
    <aside
      className="flex flex-col flex-shrink-0 bg-gray-800 border-l border-gray-700 overflow-y-auto"
      style={{ width: 'var(--right-panel-w, 260px)' }}
      aria-label="Right panel"
    >
      <div className="px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-gray-500 border-b border-gray-700/60 bg-gray-800/40 flex items-center gap-2">
        <span>Labels</span>
        <button
          type="button"
          className="ml-auto text-gray-400 transition-colors hover:text-gray-200"
          aria-label="Open labeling protocol guidance"
          title="Open labeling protocol guidance"
          onClick={() => setShowProtocolGuidance(true)}
        >
          <IcoHelp />
        </button>
      </div>
      <div className="px-3 py-3 space-y-3">
        <div>
          <label className="text-[10px] text-gray-500" htmlFor="default-label">
            {selectedCount ? 'Label for selection' : 'Default for new shapes'}
          </label>
          <select
            id="default-label"
            className="input mt-1 text-xs"
            value={labelSelectValue}
            onChange={(e) => {
              const v = e.target.value
              if (selectedCount) {
                if (v === MIXED_SELECTION_LABEL) return
                pushHistory()
                assignLabelToSelected(v)
                markDirty()
                // Also update the default so the next drawn shapes match.
                setDefaultDrawLabel(v)
              } else {
                setDefaultDrawLabel(v)
              }
            }}
            title={
              selectedCount
                ? 'Apply this label to the selected shapes. Pick "(No label)" to clear their labels.'
                : 'Label stamped on new shapes — drawn boxes/polygons, Smart / magic-wand previews committed with Enter, and AI predictions from the Detect button. Pick "(No label)" to keep them raw and assign classes later.'
            }
          >
            {selectedCount && selectionLabelValue === MIXED_SELECTION_LABEL && (
              <option value={MIXED_SELECTION_LABEL} disabled>
                (Mixed labels)
              </option>
            )}
            <option value="">(No label)</option>
            {labels.map((l) => (
              <option key={l} value={l}>
                {l}
              </option>
            ))}
          </select>
          {selectedPolygons.length === 1 && selectedBoxes.length === 0 && (
            <button
              type="button"
              className="btn-secondary mt-2 w-full text-[11px]"
              disabled={!canSmartEditSelectedPolygon}
              onClick={() => {
                if (beginSamPolygonEdit(selectedPolygons[0].id)) {
                  addToast('Smart edit target set. Add prompt points, then press Enter to replace only this polygon.', 'info', 5000)
                }
              }}
              title={
                canSmartEditSelectedPolygon
                  ? 'Explicitly use the Smart tool to replace this polygon geometry. Ordinary selection alone never enables replacement.'
                  : 'Load a point-prompt model to edit this polygon with Smart.'
              }
            >
              {samEditTargetPolygonId === selectedPolygons[0].id
                ? 'Smart edit active'
                : 'Edit selected polygon with Smart'}
            </button>
          )}
        </div>

        <div className="border-t border-gray-700/60 pt-2 space-y-1">
          <p className="text-[10px] text-gray-500">Class attributes</p>
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <p className="text-[10px] text-gray-500 w-24 shrink-0">Repair condition</p>
              <select
                className={`input text-[11px] py-1 flex-1 min-w-0 ${canEditRepairCondition ? '' : 'opacity-60'}`}
                value={repairConditionSelectValue}
                disabled={!canEditRepairCondition}
                onChange={(e) => {
                  const v = e.target.value
                  if (v === MIXED_SELECTION_VALUE) return
                  assignRepairConditionToSelected(v)
                }}
                title="Apply repair condition to selected repair annotations."
              >
                {repairConditionSelectValue === MIXED_SELECTION_VALUE && (
                  <option value={MIXED_SELECTION_VALUE} disabled>
                    (Mixed)
                  </option>
                )}
                {REPAIR_CONDITION_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-2">
              <p className="text-[10px] text-gray-500 w-24 shrink-0">Crack type</p>
              <select
                className={`input text-[11px] py-1 flex-1 min-w-0 ${canEditCrackType ? '' : 'opacity-60'}`}
                value={crackTypeSelectValue}
                disabled={!canEditCrackType}
                onChange={(e) => {
                  const v = e.target.value
                  if (v === MIXED_SELECTION_VALUE) return
                  assignCrackTypeToSelected(v)
                }}
                title="Apply crack type metadata to selected sealed repair annotations."
              >
                {crackTypeSelectValue === MIXED_SELECTION_VALUE && (
                  <option value={MIXED_SELECTION_VALUE} disabled>
                    (Mixed)
                  </option>
                )}
                {crackTypeOptions.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <div className="border-t border-gray-700/60 pt-2 space-y-1">
          <p className="text-[10px] text-gray-500">Quality attributes</p>
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <p className="text-[10px] text-gray-500 w-16 shrink-0">Severity</p>
              <select
                className={`input text-[11px] py-1 flex-1 min-w-0 ${canEditQualityAttributes ? '' : 'opacity-60'}`}
                value={severitySelectValue}
                disabled={!canEditQualityAttributes}
                onChange={(e) => {
                  const v = e.target.value
                  if (v === MIXED_SELECTION_VALUE) return
                  assignSeverityToSelected(v)
                }}
                title="Apply severity to selected shapes."
              >
                {selectedCount && severitySelectValue === MIXED_SELECTION_VALUE && (
                  <option value={MIXED_SELECTION_VALUE} disabled>
                    (Mixed)
                  </option>
                )}
                {SEVERITY_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-2">
              <p className="text-[10px] text-gray-500 w-16 shrink-0">Visibility</p>
              <select
                className={`input text-[11px] py-1 flex-1 min-w-0 ${canEditQualityAttributes ? '' : 'opacity-60'}`}
                value={visibilitySelectValue}
                disabled={!canEditQualityAttributes}
                onChange={(e) => {
                  const v = e.target.value
                  if (v === MIXED_SELECTION_VALUE) return
                  assignVisibilityToSelected(v)
                }}
                title="Apply visibility to selected shapes."
              >
                {selectedCount && visibilitySelectValue === MIXED_SELECTION_VALUE && (
                  <option value={MIXED_SELECTION_VALUE} disabled>
                    (Mixed)
                  </option>
                )}
                {VISIBILITY_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-2">
              <p className="text-[10px] text-gray-500 w-16 shrink-0">Confidence</p>
              <select
                className={`input text-[11px] py-1 flex-1 min-w-0 ${canEditQualityAttributes ? '' : 'opacity-60'}`}
                value={confidenceSelectValue}
                disabled={!canEditQualityAttributes}
                onChange={(e) => {
                  const v = e.target.value
                  if (v === MIXED_SELECTION_VALUE) return
                  assignConfidenceToSelected(v)
                }}
                title="Apply confidence to selected shapes."
              >
                {selectedCount && confidenceSelectValue === MIXED_SELECTION_VALUE && (
                  <option value={MIXED_SELECTION_VALUE} disabled>
                    (Mixed)
                  </option>
                )}
                {CONFIDENCE_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
            <label className="flex items-center gap-2 text-[11px] text-gray-300">
              <input
                type="checkbox"
                className="rounded border-gray-600"
                checked={saveSeverityAnnotations}
                disabled={!canEditQualityAttributes}
                onChange={(e) => setSaveSeverityAnnotations(e.target.checked)}
              />
              <span>Save severity annotations</span>
            </label>
          </div>
        </div>

        <div className="border-t border-gray-700/60 pt-2">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-gray-500">Instance IDs</p>
          <p className="text-[10px] text-gray-500">Edit existing assignments or control draw mode.</p>
        </div>

        <div className="rounded border border-gray-700/70 bg-gray-900/40 p-2 space-y-1.5">
          <div className={`space-y-1.5 ${selectedCount ? '' : 'opacity-60'}`}>
            <div className="flex items-center justify-between gap-2">
              <p className="text-[10px] uppercase tracking-wide text-gray-500">Edit assignment</p>
              <span className="text-[10px] text-gray-400 tabular-nums">
                {!selectedCount
                  ? 'No selection'
                  : selectedSingleInstanceId
                    ? `Current #${selectedSingleInstanceId}`
                    : `Mixed (${selectedInstanceIds.size})`}
              </span>
            </div>

            <div className="flex items-center gap-1">
              <input
                className="input text-[11px] py-1 min-w-0 flex-1"
                type="number"
                min={1}
                step={1}
                value={instanceTargetText}
                disabled={!selectedCount}
                placeholder="Target ID"
                aria-label="Target instance ID"
                onChange={(e) => setInstanceTargetText(e.target.value)}
              />
              <button
                type="button"
                className="btn-secondary text-[10px] py-1 px-2 shrink-0"
                disabled={!selectedCount}
                onClick={() => setInstanceTargetText(String(nextFreeInstanceId))}
                title="Use the next unused instance ID"
              >
                Next free
              </button>
            </div>

            <div className="grid grid-cols-2 gap-1 text-[10px] text-gray-400">
              <label
                className={`flex items-center gap-1.5 rounded border border-gray-700/70 px-2 py-1 ${
                  selectedSingleInstanceId ? 'cursor-pointer' : 'opacity-50'
                }`}
                title="Rename every box and polygon that shares the selected instance ID."
              >
                <input
                  type="radio"
                  name="instance-edit-scope"
                  checked={instanceEditScope === 'whole'}
                  disabled={!selectedSingleInstanceId}
                  onChange={() => setInstanceEditScope('whole')}
                />
                Whole instance
              </label>
              <label
                className="flex items-center gap-1.5 rounded border border-gray-700/70 px-2 py-1 cursor-pointer"
                title="Change only the explicitly selected annotations."
              >
                <input
                  type="radio"
                  name="instance-edit-scope"
                  checked={instanceEditScope === 'selected'}
                  disabled={!selectedCount}
                  onChange={() => setInstanceEditScope('selected')}
                />
                Selected only
              </label>
            </div>

            {targetMergesExistingInstance && (
              <p className="text-[10px] text-amber-400">
                Target #{parsedInstanceTarget} already exists. Applying will merge the assignments.
              </p>
            )}
            {selectedOnlySplitsInstance && (
              <p className="text-[10px] text-amber-400">
                Selected-only mode will leave other members of instance #{selectedSingleInstanceId} unchanged.
              </p>
            )}

            <div className="grid grid-cols-2 gap-1">
              <button
                type="button"
                className="btn-primary text-[10px] py-1"
                disabled={!selectedCount || !parsedInstanceTarget}
                onClick={() => {
                  if (!parsedInstanceTarget) {
                    addToast('Enter a positive integer instance ID.', 'warning', 1800)
                    return
                  }
                  const changed =
                    instanceEditScope === 'whole' && selectedSingleInstanceId
                      ? renameInstanceId(selectedSingleInstanceId, parsedInstanceTarget)
                      : assignInstanceIdToSelected(parsedInstanceTarget)
                  if (changed) {
                    addToast(`Assigned instance #${parsedInstanceTarget}.`, 'success', 1600)
                  } else {
                    addToast('The selected annotations already use that instance ID.', 'info', 1600)
                  }
                }}
                title="Apply the target instance ID"
              >
                Apply ID
              </button>
              <button
                type="button"
                className="btn-secondary text-[10px] py-1"
                disabled={!selectedSingleInstanceId}
                onClick={() => {
                  if (!selectedSingleInstanceId) return
                  selectInstance(selectedSingleInstanceId)
                }}
                title="Select every box and polygon with this instance ID"
              >
                Select whole
              </button>
            </div>
          </div>

          <div className="border-t border-gray-700/60 pt-1.5" />

          <div className="flex items-center justify-between gap-2">
            <p className="text-[10px] uppercase tracking-wide text-gray-500">Draw instance</p>
            <span className="text-[10px] text-gray-400 tabular-nums">
              {effectiveActiveInstanceId ? `#${effectiveActiveInstanceId}` : '—'}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1">
            <button
              type="button"
              className={`btn-secondary text-[10px] py-1 ${instanceDrawMode === 'auto' ? 'ring-1 ring-blue-500/60' : ''}`}
              onClick={() => setInstanceDrawAuto()}
              title="Auto instance mode"
            >
              Auto
            </button>
            <button
              type="button"
              className={`btn-secondary text-[10px] py-1 ${instanceDrawMode === 'selected' ? 'ring-1 ring-blue-500/60' : ''}`}
              disabled={!selectedSingleInstanceId}
              onClick={() => {
                const ok = useSelectedInstanceForDraw()
                if (!ok) addToast('Select one instance first.', 'warning', 1800)
              }}
              title="Use selected instance"
            >
              Use selected
            </button>
            <button
              type="button"
              className={`btn-secondary text-[10px] py-1 ${instanceDrawMode === 'new' ? 'ring-1 ring-blue-500/60' : ''}`}
              onClick={() => {
                const next = startNewInstanceForDraw()
                addToast(`Started instance #${next}.`, 'info', 1500)
              }}
              title="Start new instance"
            >
              New
            </button>
          </div>
          <button
            type="button"
            className="btn-secondary w-full text-[10px] py-1"
            onClick={() => {
              const generated = generateBoxesFromInstances()
              if (generated > 0) addToast(`Generated ${generated} instance box(es).`, 'success', 1800)
              else addToast('No missing instance boxes to generate.', 'info', 1600)
            }}
            title="Generate shared boxes for missing instances"
          >
            Generate boxes
          </button>
        </div>

        <div className="border-t border-gray-700/60 pt-2">
          <section aria-labelledby="annotation-review-heading"
            className="space-y-2 rounded border border-amber-900/60 bg-amber-950/20 p-2">
            <h3 id="annotation-review-heading" className="text-xs font-semibold text-amber-200">Annotation Review</h3>
            <p role="status" className="text-[11px] text-gray-300">{annotationReviewStatus}</p>

            <label className="flex items-center gap-2 text-xs text-gray-300">
              <input
                type="checkbox"
                className="rounded border-gray-600"
                checked={reviewNeedsValue === true}
                disabled={!selectedCount}
                ref={(el) => {
                  if (el) el.indeterminate = reviewNeedsValue === null
                }}
                onChange={(e) => {
                  assignNeedsReviewToSelected(e.target.checked)
                }}
                title="Apply review-needed flag to selected shapes."
              />
              Needs review
              {reviewNeedsValue === null && <span className="text-[10px] text-amber-300">(Mixed)</span>}
            </label>

            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <label className="text-[10px] text-gray-400">Candidate classes</label>
                {candidateSelection.mixed && <span className="text-[10px] text-amber-400">(Mixed)</span>}
              </div>
              <div
                className="max-h-28 overflow-y-auto rounded border border-gray-700/70 bg-gray-900/40 px-2 py-1.5 space-y-1"
                title="Candidate classes for selected shapes."
              >
                {labels.map((l) => {
                  const checked = candidateSelection.value.includes(l)
                  return (
                    <label key={l} className="flex items-center gap-2 text-[11px] text-gray-300">
                      <input
                        type="checkbox"
                        className="rounded border-gray-600"
                        checked={checked}
                        disabled={!selectedCount}
                        onChange={(e) => {
                          const current = new Set(candidateSelection.value)
                          if (e.target.checked) current.add(l)
                          else current.delete(l)
                          assignCandidateClassesToSelected([...current].sort((a, b) => a.localeCompare(b)))
                        }}
                      />
                      <span>{l}</span>
                    </label>
                  )
                })}
                {labels.length === 0 && (
                  <p className="text-[10px] text-gray-500">No labels configured.</p>
                )}
              </div>
            </div>

            {selectedCount && reviewNeedsValue === true && (
                <button
                  type="button"
                  className="btn-secondary text-xs py-1 px-2"
                  onClick={() => assignReviewStatusToSelected('reviewed')}
                  title="Mark selected annotations as quality-reviewed. Use Save to persist."
                >
                  Mark annotation reviewed
                </button>
            )}
          </section>
        </div>

      </div>

      <div className="border-t border-gray-700/60" />

      <div className="px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-gray-500 border-b border-gray-700/60 bg-gray-800/40 flex items-center gap-2">
        <span className="truncate">
          AI Model
          {aiStatus?.model && (
            <>
              <span className="normal-case font-mono text-blue-300"> {aiStatus.model}</span>
            </>
          )}
        </span>
        <button
          type="button"
          className="ml-auto text-gray-400 hover:text-gray-200 transition-colors"
          aria-label="AI model info"
          title="AI model info"
          onClick={() => {
            setShowAIInfo((v) => {
              const next = !v
              if (next) refreshAiInfoAnchor()
              return next
            })
          }}
          ref={aiInfoBtnRef}
        >
          <IcoInfo />
        </button>
      </div>
      <div className="px-3 py-3 space-y-2">
        <p className="text-[11px] text-gray-600 leading-snug">
          Leave prompt empty to detect all objects.
        </p>

        {(isSamSelected || supportsMaskPrompt) && (
          <label className="flex items-center gap-2 text-xs text-gray-300 select-none">
            <input
              type="checkbox"
              className="rounded border-gray-600"
              checked={useMaskPrompt}
              onChange={(e) => setUseMaskPrompt(e.target.checked)}
              disabled={!supportsMaskPrompt}
            />
            <span className={!supportsMaskPrompt ? 'text-gray-600' : ''}>Use selected polygon as mask prompt</span>
          </label>
        )}

        {isSam3 && selectedBoxes.length > 0 && (
          <div className="rounded border border-gray-700/70 bg-gray-900/40 p-2 space-y-1.5">
            <p className="text-[10px] uppercase tracking-wide text-gray-500">SAM3 Box Prompt Signs</p>
            {selectedBoxes.map((box, idx) => (
              <div key={box.id} className="flex items-center justify-between gap-2 text-[11px]">
                <span className="text-gray-400 truncate">
                  Box {idx + 1}
                </span>
                <select
                  className="input py-1 text-[11px] w-28"
                  value={String(samBoxPromptSigns[box.id] ?? 1)}
                  onChange={(e) => {
                    const sign = e.target.value === '0' ? 0 : 1
                    setSamBoxPromptSigns((prev) => ({ ...prev, [box.id]: sign }))
                  }}
                >
                  <option value="1">Positive</option>
                  <option value="0">Negative</option>
                </select>
              </div>
            ))}
          </div>
        )}

        <input
          className="input text-xs"
          placeholder={isSam1Or2 ? 'Text prompt is not supported for SAM1/SAM2' : 'Prompt (e.g. crack, pothole)'}
          value={promptText}
          onChange={(e) => setPromptText(e.target.value)}
          disabled={isSam1Or2}
        />
        <button
          type="button"
          className="btn-primary w-full text-xs py-2"
          disabled={runningPrediction || savingOrLoading || currentImageId === null}
          onClick={() => void runPredict()}
        >
          {runningPrediction ? 'Predicting…' : 'Detect'}
        </button>
      </div>

      <div className="border-t border-gray-700/60" />

      <div className="px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-gray-500 border-b border-gray-700/60 bg-gray-800/40">
        Export dataset
      </div>
      <div className="px-3 py-3 space-y-2">
        <div className="text-[11px] text-gray-500">
          Selected:{' '}
          <span className="text-gray-400">
            {selectedFormatLabels.join(', ') || '—'}
          </span>
        </div>
        {currentImageId !== null && !savingOrLoading && !boxes.length && !polygons.length && (
          <label className="flex items-center gap-2 text-xs text-gray-300">
            <input type="checkbox"
              checked={emptyConfirmation?.imageId === currentImageId && emptyConfirmation.datasetVersion === datasetVersion}
              onChange={(event) => void confirmEmptyImage(event.target.checked)} />
            Confirm empty image on save
          </label>
        )}
        <div className="flex flex-col gap-1.5 max-h-72 overflow-visible">
          {selectableFormats.map((f) => (
            <label key={f} className="flex items-center gap-2 text-xs text-gray-300 cursor-pointer">
              <input
                type="checkbox"
                checked={selectedFormats.has(f)}
                onChange={() => toggleFormat(f)}
                className="rounded border-gray-600"
              />
              <span>{formatExportLabel(f)}</span>
            </label>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            className="btn-secondary w-full text-xs py-2"
            onClick={selectAllFormats}
            disabled={exporting || allSelectableSelected || selectableFormats.length === 0}
          >
            Select all
          </button>
          <button
            type="button"
            className="btn-secondary w-full text-xs py-2"
            onClick={() => setSelectedExportFormats([])}
            disabled={exporting || selectedExportFormats.length === 0}
          >
            Clear selection
          </button>
        </div>
        <button
          type="button"
          className="btn-primary w-full text-xs py-2"
          onClick={() => void runExport()}
          disabled={exporting}
        >
          {exporting ? 'Exporting…' : 'Convert dataset'}
        </button>
        {exporting && jobId && jobCancellable && (
          <button
            type="button"
            className="btn-secondary w-full text-xs py-1.5"
            onClick={() => {
              setJobCancellable(false)
              void api.cancelExport(jobId).catch((err: unknown) => {
                const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Could not cancel the export.'
                addToast(msg, 'warning', 4000)
              })
            }}
            title="Stop the export while it is still reading annotations; no files are changed."
          >
            Cancel export
          </button>
        )}
        {jobMsg && <p className="text-[10px] text-gray-500 font-mono leading-snug break-words">{jobMsg}</p>}
      </div>
      {showAIInfo && aiInfoPos && (
        <div
          ref={aiInfoPopRef}
          className="fixed z-[9999] rounded border border-gray-700/70 bg-gray-900/95 shadow-lg px-2.5 py-2 text-[11px] text-gray-400 leading-snug"
          role="dialog"
          aria-label="AI model info popup"
          style={{ left: aiInfoPos.left, top: aiInfoPos.top, width: aiInfoPos.width }}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-gray-300">Model</span>
            <span className="font-mono text-gray-400 truncate">{infoModelText}</span>
          </div>
          <div className="flex items-center justify-between gap-2 mt-1">
            <span className="text-gray-300">Box prompt</span>
            <span className="font-mono text-gray-400">{infoBoxPromptText}</span>
          </div>
          <div className="flex items-center justify-between gap-2 mt-1">
            <span className="text-gray-300">Point prompt</span>
            <span className="font-mono text-gray-400">{infoPointPromptText}</span>
          </div>
          <div className="flex items-center justify-between gap-2 mt-1">
            <span className="text-gray-300">Mask prompt (polygon)</span>
            <span className="font-mono text-gray-400">{infoMaskPromptText}</span>
          </div>
          <div className="flex items-center justify-between gap-2 mt-1">
            <span className="text-gray-300">Text prompt</span>
            <span className="font-mono text-gray-400">{infoTextPromptText}</span>
          </div>
          {promptFamily === 'none' && (
            <p className="mt-2 text-gray-500">
              Non-SAM models: the prompt is used to filter results — only predictions whose label contains the prompt text are kept.
            </p>
          )}
          {isYoloESelected && (
            <p className="mt-2 text-gray-500">
              YOLO26-E: use text and/or selected boxes as prompts. Point and polygon mask prompts are not supported.
            </p>
          )}
          {isSamSelected && !isSam3 && (
            <p className="mt-2 text-gray-500">
              SAM v1/v2: text prompts are not supported. Use prompt points or a box prompt to guide the model.
            </p>
          )}
          {isSam3 && (
            <p className="mt-2 text-gray-500">
              SAM 3: you can use points/boxes and optionally a text prompt to guide inference.
            </p>
          )}
        </div>
      )}
      {showProtocolGuidance && (
        <LabelingProtocolDialog onClose={() => setShowProtocolGuidance(false)} />
      )}
    </aside>
  )
}
