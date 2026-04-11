import React, { type ReactNode } from 'react'

interface ModalShellProps {
  title: string
  children: ReactNode
  footer?: ReactNode
  onClose: () => void
  widthClass?: string
  /** Optional anchor (near-button placement parity with CTk utilities). */
  anchorRect?: { left: number; top: number; width: number; height: number } | null
  /** How to align horizontally to anchor (default: center). */
  anchorAlign?: 'center' | 'right'
}

export default function ModalShell({
  title,
  children,
  footer,
  onClose,
  widthClass = 'max-w-lg',
  anchorRect = null,
  anchorAlign = 'center',
}: ModalShellProps) {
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
        <div className="flex-1 overflow-y-auto px-5 py-4">{children}</div>
        {footer != null && (
          <div className="px-5 py-3 border-t border-gray-700 flex-shrink-0 flex justify-end gap-2">
            {footer}
          </div>
        )}
      </div>
    </div>
  )
}
