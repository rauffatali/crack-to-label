import { useState, useMemo, useRef, useEffect } from 'react'
import ModalShell from './ModalShell'
import { useStore } from '../../store'
import { api } from '../../api/client'

interface LabelDialogProps {
  onClose: () => void
}

/**
 * Web counterpart to `gui/ctk/utils.py` LabelSelectionDialog:
 * pick existing, add (comma-separated), remove, rename with conditional visibility.
 */
export default function LabelDialog({ onClose }: LabelDialogProps) {
  const storeLabels = useStore((s) => s.labels)
  const setLabels = useStore((s) => s.setLabels)
  const propagateLabelRenames = useStore((s) => s.propagateLabelRenames)
  const replaceLabelInAnnotations = useStore((s) => s.replaceLabelInAnnotations)
  const addToast = useStore((s) => s.addToast)

  const [working, setWorking] = useState<string[]>(() => [...storeLabels])
  const [dropdownSel, setDropdownSel] = useState<string>(() => storeLabels[0] ?? '')
  const [inputText, setInputText] = useState<string>(() => storeLabels[0] ?? '')
  const [saving, setSaving] = useState(false)
  /** Ordered renames for CTk parity: update annotation label strings on Apply. */
  const renameLogRef = useRef<{ from: string; to: string }[]>([])

  useEffect(() => {
    renameLogRef.current = []
  }, [])

  const renameVisible = useMemo(() => {
    const t = inputText.trim()
    if (!t || !dropdownSel || !working.includes(dropdownSel)) return false
    if (t === dropdownSel) return false
    if (working.includes(t)) return false
    return true
  }, [inputText, dropdownSel, working])

  const onDropdownChange = (v: string) => {
    setDropdownSel(v)
    setInputText(v)
  }

  const addLabels = () => {
    const parts = inputText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
    if (parts.length === 0) {
      addToast('Type one or more labels (comma-separated).', 'warning')
      return
    }
    const next = [...working]
    let added = 0
    for (const p of parts) {
      if (!next.includes(p)) {
        next.push(p)
        added++
      }
    }
    if (added === 0) {
      addToast('All typed labels already exist.', 'info', 2000)
      return
    }
    addToast(`Added ${added} label(s).`, 'success', 2000)
    setWorking(next)
    if (!(dropdownSel && next.includes(dropdownSel))) {
      const first = next[0] ?? ''
      setDropdownSel(first)
      setInputText(first)
    }
  }

  const removeLabel = () => {
    if (!dropdownSel || !working.includes(dropdownSel)) {
      addToast('Select a label in the list first.', 'warning')
      return
    }
    const removed = dropdownSel
    if (!window.confirm(`Remove '${removed}' from class list?\n\nAny existing annotations using this label will be cleared (set to empty).`)) {
      return
    }
    const next = working.filter((x) => x !== removed)
    addToast(`Removed “${removed}”.`, 'info', 2000)
    setWorking(next)
    const first = next[0] ?? ''
    setDropdownSel(first)
    setInputText(first)
  }

  const renameLabel = () => {
    if (!renameVisible) return
    const to = inputText.trim()
    const prev = dropdownSel
    renameLogRef.current.push({ from: prev, to })
    const next = working.map((x) => (x === prev ? to : x))
    addToast(`Renamed “${prev}” → “${to}”.`, 'success', 2500)
    setWorking(next)
    setDropdownSel(to)
    setInputText(to)
  }

  const handleApply = async () => {
    if (working.length === 0) {
      addToast('At least one label is required.', 'warning')
      return
    }
    setSaving(true)
    try {
      const renameLog = renameLogRef.current.slice()
      const removed = storeLabels.filter((x) => !working.includes(x))
      await api.updateDatasetLabels(working)
      propagateLabelRenames(renameLog)
      // CTk parity: removed label strings in current annotations become "".
      for (const lbl of removed) {
        replaceLabelInAnnotations(lbl, '')
      }
      renameLogRef.current = []
      setLabels(working)
      addToast(`Saved ${working.length} label(s).`, 'success', 2000)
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
      title="Class labels"
      onClose={onClose}
      widthClass="max-w-md"
      footer={
        <>
          <button type="button" className="btn-secondary" onClick={onClose} disabled={saving}>
            Cancel
          </button>
          <button type="button" className="btn-primary" onClick={() => void handleApply()} disabled={saving}>
            {saving ? 'Saving…' : 'Apply'}
          </button>
        </>
      }
    >
      <p className="text-xs text-gray-400 mb-3">
        Manage classes for the loaded dataset (server session). Renames update the class list and matching box/polygon labels **on the current image** in the editor (save to persist files).
      </p>

      <label className="label-text" htmlFor="label-pick">
        Existing labels
      </label>
      <select
        id="label-pick"
        className="input mt-1 text-xs"
        value={dropdownSel}
        onChange={(e) => onDropdownChange(e.target.value)}
      >
        {working.length === 0 ? (
          <option value="">—</option>
        ) : (
          working.map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))
        )}
      </select>

      <label className="label-text mt-3 block" htmlFor="label-input">
        Select, type, add, or rename
      </label>
      <input
        id="label-input"
        type="text"
        className="input mt-1 font-mono text-xs"
        value={inputText}
        onChange={(e) => setInputText(e.target.value)}
        spellCheck={false}
        placeholder="e.g. crack or crack, spalling"
      />

      <div className="flex flex-wrap gap-2 mt-4">
        <button type="button" className="btn-secondary text-xs px-3 py-1.5 bg-green-900/40 border-green-700" onClick={addLabels}>
          Add new
        </button>
        <button
          type="button"
          className="btn-secondary text-xs px-3 py-1.5 bg-red-900/40 border-red-800"
          onClick={removeLabel}
          disabled={!dropdownSel}
        >
          Remove
        </button>
        {renameVisible && (
          <button
            type="button"
            className="btn-secondary text-xs px-3 py-1.5 bg-amber-900/40 border-amber-700"
            onClick={renameLabel}
          >
            Rename
          </button>
        )}
      </div>
    </ModalShell>
  )
}
