export type AnnotatorEntryIntent = 'standard' | 'human-loop' | 'preview'

const KEY = 'crackToLabelAnnotatorEntryIntent'

export function allowAnnotatorEntry(intent: AnnotatorEntryIntent): void {
  window.sessionStorage.setItem(KEY, intent)
}

export function consumeAnnotatorEntryIntent(): AnnotatorEntryIntent | null {
  const raw = window.sessionStorage.getItem(KEY)
  window.sessionStorage.removeItem(KEY)
  if (raw === 'standard' || raw === 'human-loop' || raw === 'preview') return raw
  return null
}
