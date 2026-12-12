import React, { type ReactNode } from 'react'

interface ModalShellProps {
  containFocus?: boolean
  title: string
  children: ReactNode
  footer?: ReactNode
  onClose: () => void
  widthClass?: string
  bodyClassName?: string
  /** Optional anchor (near-button placement parity with CTk utilities). */
  anchorRect?: { left: number; top: number; width: number; height: number } | null
  /** How to align horizontally to anchor (default: center). */
  anchorAlign?: 'center' | 'right'
}

export default function ModalShell({
  containFocus = false,
  title,
  children,
  footer,
  onClose,
  widthClass = 'max-w-lg',
  bodyClassName = 'overflow-y-auto px-5 py-4',
  anchorRect = null,
  anchorAlign = 'center',
}: ModalShellProps) {
  const dialog = React.useRef<HTMLDivElement>(null)
  React.useEffect(() => {
    if (!containFocus) return
    const previous = document.activeElement
    dialog.current?.focus()
    return () => { if (previous instanceof HTMLElement) previous.focus() }
  }, [containFocus])

  React.useEffect(() => {
    if (!containFocus) return
    // A disabled submit button can leave focus on the document during a load.
    function capture(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        onClose()
      } else if (document.activeElement === document.body) {
        dialog.current?.focus()
        event.stopPropagation()
      }
    }
    window.addEventListener('keydown', capture, true)
    return () => window.removeEventListener('keydown', capture, true)
  }, [containFocus, onClose])

  function handleKey(event: React.KeyboardEvent) {
    event.stopPropagation()
    if (event.key !== 'Tab') return
    const items = Array.from(event.currentTarget.querySelectorAll<HTMLElement>(
      'button:enabled, input:enabled, select:enabled, a[href], textarea:enabled, summary',
    )).filter(item => item.getClientRects().length)
    const first = items[0], last = items[items.length - 1]
    if (event.target === (event.shiftKey ? first : last) || event.target === dialog.current) {
      event.preventDefault()
      const next = event.shiftKey ? last : first
      next?.focus()
    }
  }
  const anchored = Boolean(anchorRect)
  const alignRight = anchored && anchorAlign === 'right'
  const style: React.CSSProperties | undefined =
    anchored && typeof window !== 'undefined'
      ? {
          position: 'fixed',
          left: Math.max(
            12,
            Math.min(
              window.innerWidth - 12,
              alignRight
                ? anchorRect!.left + anchorRect!.width
                : anchorRect!.left + anchorRect!.width / 2,
            ),
          ),
          top: Math.max(
            12,
            Math.min(window.innerHeight - 12, anchorRect!.top + anchorRect!.height + 10),
          ),
          transform: alignRight ? 'translateX(-100%)' : 'translateX(-50%)',
        }
      : undefined

  return (
    <div className="modal-backdrop" onClick={onClose} role="presentation">
      <div
        className={`modal-box flex flex-col ${widthClass} max-h-[85vh] ${anchored ? '' : ''}`}
        style={style}
        onClick={(e) => e.stopPropagation()}
        ref={dialog}
        tabIndex={containFocus ? -1 : undefined}
        onKeyDown={containFocus ? handleKey : undefined}
        role="dialog"
        aria-modal="true"
        aria-labelledby="modal-title"
      >
        <div className="flex items-center justify-between px-5 py-3 border-b border-gray-700 flex-shrink-0">
          <h2 id="modal-title" className="text-base font-semibold text-gray-100">
            {title}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="btn-ghost btn-icon text-gray-400 hover:text-gray-100"
            aria-label="Close"
          >
            ✕
          </button>
        </div>
        <div className={`min-h-0 flex-1 ${bodyClassName}`}>{children}</div>
        {footer != null && (
          <div className="px-5 py-3 border-t border-gray-700 flex-shrink-0 flex justify-end gap-2">
            {footer}
          </div>
        )}
      </div>
    </div>
  )
}
