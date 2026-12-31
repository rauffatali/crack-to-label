import { useEffect, useMemo, useRef, useState } from 'react'
import ModalShell from './ModalShell'
import { selectHasUnsavedChanges, useStore } from '../../store'
import { api } from '../../api/client'

interface LabelDialogProps {
  onClose: () => void
}

interface PendingMap {
  from: string
  to: string
}

export default function LabelDialog({ onClose }: LabelDialogProps) {
  const storeLabels = useStore((s) => s.labels)
  const sourceLabels = useStore((s) => s.sourceLabels)
  const setLabels = useStore((s) => s.setLabels)
  const propagateLabelRenames = useStore((s) => s.propagateLabelRenames)
  const replaceLabelInAnnotations = useStore((s) => s.replaceLabelInAnnotations)
  const rebaselineCurrentHistory = useStore((s) => s.rebaselineCurrentHistory)
  const hasUnsavedChanges = useStore(selectHasUnsavedChanges)
  const loadReviewIndex = useStore((s) => s.loadReviewIndex)
  const addToast = useStore((s) => s.addToast)

  const [workingAssignments, setWorkingAssignments] = useState<string[]>(() => [...storeLabels])
  const [existingSel, setExistingSel] = useState<string>('')
  const [assignmentSel, setAssignmentSel] = useState<string>('')
  const [newAssignmentInput, setNewAssignmentInput] = useState<string>('')
  const [pendingMaps, setPendingMaps] = useState<PendingMap[]>([])
  const [saving, setSaving] = useState(false)

  const renameLogRef = useRef<PendingMap[]>([])

  useEffect(() => {
    renameLogRef.current = []
  }, [])

  const existingOptions = useMemo(() => {
    const out: string[] = []
    const seen = new Set<string>()
    for (const raw of sourceLabels) {
      const t = String(raw ?? '').trim()
      if (!t || seen.has(t)) continue
      seen.add(t)
      out.push(t)
    }
    return out
  }, [sourceLabels])

  const addAssignment = () => {
    const raw = newAssignmentInput.trim()
    if (!raw) {
      addToast('Type an assignment label first.', 'warning')
      return
    }
    if (workingAssignments.includes(raw)) {
      addToast('Assignment label already exists.', 'info', 2000)
      return
    }
    const next = [...workingAssignments, raw]
    setWorkingAssignments(next)
    if (!assignmentSel) setAssignmentSel(raw)
    setNewAssignmentInput('')
    addToast(`Added assignment label '${raw}'.`, 'success', 2000)
  }

  const prunePendingMapsForLabel = (label: string) => {
    const next = pendingMaps.filter((m) => m.from !== label && m.to !== label)
    if (next.length !== pendingMaps.length) {
      setPendingMaps(next)
      renameLogRef.current = next
    }
  }

  const removeAssignment = () => {
    if (!assignmentSel || !workingAssignments.includes(assignmentSel)) {
      addToast('Select an assignment label first.', 'warning')
      return
    }
    const removed = assignmentSel
    if (!window.confirm(`Remove assignment label '${removed}'?\n\nAny existing annotations using this label will be cleared (set to empty).`)) {
      return
    }
    const next = workingAssignments.filter((x) => x !== removed)
    setWorkingAssignments(next)
    prunePendingMapsForLabel(removed)
    if (assignmentSel === removed) setAssignmentSel('')
    addToast(`Removed assignment label '${removed}'.`, 'info', 2000)
  }

  const queueMap = () => {
    const from = String(existingSel ?? '').trim()
    const typedAssignment = newAssignmentInput.trim()
    const selectedAssignment = String(assignmentSel ?? '').trim()
    const to = typedAssignment || selectedAssignment
    if (!from) {
      addToast('Select an existing label first.', 'warning')
      return
    }
    if (!to) {
      addToast('Select an assignment label or type a new assignment label.', 'warning')
      return
    }
    if (from === to) {
      addToast('Existing and assignment labels are identical.', 'info', 2000)
      return
    }

    const nextAssignments = workingAssignments.filter((x) => x !== from)
    if (!nextAssignments.includes(to)) {
      nextAssignments.push(to)
    }
    setWorkingAssignments(nextAssignments)
    setAssignmentSel((current) => {
      if (current === from || !nextAssignments.includes(current)) return to
      return current
    })
    const next = [...pendingMaps.filter((m) => m.from !== from), { from, to }]
    setPendingMaps(next)
    renameLogRef.current = next
    setNewAssignmentInput('')
    addToast(`Queued rename '${from}' -> '${to}'.`, 'success', 2000)
  }

  const removePendingMap = (from: string) => {
    const next = pendingMaps.filter((m) => m.from !== from)
    setPendingMaps(next)
    renameLogRef.current = next
  }

  const handleApply = async () => {
    if (workingAssignments.length === 0) {
      addToast('At least one assignment label is required.', 'warning')
      return
    }

    setSaving(true)
    try {
      const hadUnsavedBefore = hasUnsavedChanges
      const renameLog = renameLogRef.current.slice()
      const removed = storeLabels.filter((x) => !workingAssignments.includes(x))

      await api.updateDatasetLabels(workingAssignments, renameLog)
      propagateLabelRenames(renameLog)

      for (const lbl of removed) {
        replaceLabelInAnnotations(lbl, '')
      }

      renameLogRef.current = []
      setPendingMaps([])
      setLabels(workingAssignments)
      void loadReviewIndex()

      if (!hadUnsavedBefore) {
        rebaselineCurrentHistory()
      }

      addToast(`Saved ${workingAssignments.length} assignment label(s).`, 'success', 2000)
      onClose()
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to update labels'
      addToast(msg, 'error')
    } finally {
      setSaving(false)
    }
  }

  return (
    <ModalShell
      title="Class Mapping"
      onClose={onClose}
      widthClass="max-w-lg"
      footer={
        <>
          <button type="button" className="btn-secondary" onClick={onClose} disabled={saving}>
            Cancel
          </button>
          <button type="button" className="btn-primary" onClick={() => void handleApply()} disabled={saving}>
            {saving ? 'Saving...' : 'Apply'}
          </button>
        </>
      }
    >
      <p className="text-xs text-gray-400 mb-3">
        Select an existing label, then choose an assignment label or type a new one. Typing a new label renames the selected class.
      </p>

      <div className="space-y-3">
        <label className="label-text" htmlFor="existing-label-pick">
          Existing labels
        </label>
        <select
          id="existing-label-pick"
          className="input mt-1 text-xs"
          value={existingSel}
          onChange={(e) => setExistingSel(e.target.value)}
        >
          <option value="">(None)</option>
          {existingOptions.map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))}
        </select>

        <label className="label-text" htmlFor="assignment-label-pick">
          Assignment labels
        </label>
        <select
          id="assignment-label-pick"
          className="input mt-1 text-xs"
          value={assignmentSel}
          onChange={(e) => setAssignmentSel(e.target.value)}
        >
          <option value="">(None)</option>
          {workingAssignments.map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))}
        </select>

      </div>

      <div className="mt-3 flex gap-2">
        <button
          type="button"
          className="btn-secondary text-xs px-3 py-1.5 bg-amber-900/40 border-amber-700"
          onClick={queueMap}
        >
          {newAssignmentInput.trim() ? 'Rename' : 'Add mapping'}
        </button>
      </div>

      {pendingMaps.length > 0 && (
        <div className="mt-3 rounded border border-gray-700/70 bg-gray-900/40 p-2">
          <p className="text-[10px] uppercase tracking-wide text-gray-400 mb-2">Pending mappings</p>
          <div className="space-y-1.5">
            {pendingMaps.map((m) => (
              <div key={m.from} className="flex items-center justify-between gap-2">
                <span className="text-xs text-gray-200 font-mono">{m.from} {'->'} {m.to}</span>
                <button
                  type="button"
                  className="text-[11px] text-red-300 hover:text-red-200"
                  onClick={() => removePendingMap(m.from)}
                >
                  remove
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="mt-4 pt-3 border-t border-gray-700/70">
        <p className="text-[10px] uppercase tracking-wide text-gray-400 mb-2">Manage assignment labels</p>
        <div className="flex gap-2">
          <input
            type="text"
            className="input text-xs font-mono"
            value={newAssignmentInput}
            onChange={(e) => setNewAssignmentInput(e.target.value)}
            spellCheck={false}
            placeholder="Type assignment/rename label"
          />
          <button type="button" className="btn-secondary text-xs px-3 py-1.5 bg-green-900/40 border-green-700" onClick={addAssignment}>
            Add
          </button>
          <button type="button" className="btn-secondary text-xs px-3 py-1.5 bg-red-900/40 border-red-800" onClick={removeAssignment} disabled={!assignmentSel || !workingAssignments.includes(assignmentSel)}>
            Remove
          </button>
        </div>
      </div>
    </ModalShell>
  )
}
