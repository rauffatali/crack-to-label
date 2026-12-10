import type { ReactNode } from 'react'

function Icon({
  children,
  size = 18,
  title,
}: {
  children: ReactNode
  size?: number
  title?: string
}) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden={title ? undefined : true}
      role={title ? 'img' : 'presentation'}
    >
      {title ? <title>{title}</title> : null}
      {children}
    </svg>
  )
}

export const IcoCheck = () => (
  <Icon size={18}>
    <path d="m5 12 4 4L19 6" />
  </Icon>
)

export const IcoRefresh = () => (
  <Icon size={16}>
    <path d="M20 11a8 8 0 1 0-2 6" />
    <path d="M20 4v7h-7" />
  </Icon>
)

export const IcoArrowLeft = ({ size = 14 }: { size?: number } = {}) => (
  <Icon size={size}>
    <path d="M19 12H5M12 5l-7 7 7 7" />
  </Icon>
)

export const IcoBack = () => (
  <Icon>
    <path d="M15 18l-6-6 6-6" />
  </Icon>
)

export const IcoMap = () => (
  <Icon>
    <path d="M9 18l-6 3V6l6-3 6 3 6-3v15l-6 3-6-3z" />
    <path d="M9 3v15" />
    <path d="M15 6v15" />
  </Icon>
)

export const IcoCursor = () => (
  <Icon>
    <path d="M4 4l8 18 2-8 8-2z" />
  </Icon>
)

export const IcoBox = () => (
  <Icon>
    <rect x="5" y="5" width="14" height="14" rx="2" />
  </Icon>
)

export const IcoPolygon = () => (
  <Icon>
    <path d="M7 5l10 3 0 8-10 3-4-7z" />
  </Icon>
)

export const IcoPoints = () => (
  <Icon>
    <circle cx="12" cy="12" r="8" />
    <circle cx="12" cy="12" r="1.5" fill="currentColor" />
  </Icon>
)

export const IcoHand = () => (
  <Icon>
    <path d="M7 11V7a1 1 0 0 1 2 0v4" />
    <path d="M11 11V6a1 1 0 0 1 2 0v5" />
    <path d="M15 11V7a1 1 0 0 1 2 0v7" />
    <path d="M7 11v7a3 3 0 0 0 3 3h4a4 4 0 0 0 4-4v-2a4 4 0 0 0-4-4H9a2 2 0 0 0-2 2z" />
  </Icon>
)

export const IcoMinus = () => (
  <Icon>
    <path d="M5 12h14" />
  </Icon>
)

export const IcoPlus = () => (
  <Icon>
    <path d="M12 5v14" />
    <path d="M5 12h14" />
  </Icon>
)

export const IcoFit = () => (
  <Icon>
    <path d="M7 3H3v4" />
    <path d="M17 3h4v4" />
    <path d="M21 17v4h-4" />
    <path d="M3 17v4h4" />
    <path d="M8 8h8v8H8z" />
  </Icon>
)

export const IcoMask = () => (
  <Icon>
    <rect x="5" y="5" width="14" height="14" rx="2" />
    <path d="M5 12h14" />
  </Icon>
)

export const IcoUndo = () => (
  <Icon>
    <path d="M9 14l-4-4 4-4" />
    <path d="M20 18a8 8 0 0 0-8-8H5" />
  </Icon>
)

export const IcoRedo = () => (
  <Icon>
    <path d="M15 6l4 4-4 4" />
    <path d="M4 18a8 8 0 0 1 8-8h7" />
  </Icon>
)

export const IcoTrash = () => (
  <Icon>
    <path d="M3 6h18" />
    <path d="M8 6V4h8v2" />
    <path d="M6 6l1 16h10l1-16" />
    <path d="M10 11v6" />
    <path d="M14 11v6" />
  </Icon>
)

export const IcoSave = () => (
  <Icon>
    <path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z" />
    <path d="M7 21v-8h10v8" />
    <path d="M7 3v5h8" />
  </Icon>
)

export const IcoSettings = () => (
  <Icon>
    <path d="M12 15.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7z" />
    <path d="M19.4 15a7.8 7.8 0 0 0 .1-1l2-1.2-2-3.5-2.3.6a7.7 7.7 0 0 0-1.7-1L15 3h-6l-.5 4.9a7.7 7.7 0 0 0-1.7 1L4.5 8.3l-2 3.5L4.5 13a7.8 7.8 0 0 0 .1 1 7.8 7.8 0 0 0-.1 1l-2 1.2 2 3.5 2.3-.6a7.7 7.7 0 0 0 1.7 1L9 21h6l.5-4.9a7.7 7.7 0 0 0 1.7-1l2.3.6 2-3.5-2-1.2a7.8 7.8 0 0 0-.1-1z" />
  </Icon>
)

export const IcoWand = () => (
  <Icon>
    <path d="M4 20l10-10" />
    <path d="M7 17l-3 3" />
    <path d="M15 9l3-3" />
    <path d="M14 4l6 6" />
    <path d="M16 2l1 3" />
    <path d="M22 8l-3-1" />
    <path d="M18 12l3 1" />
    <path d="M12 6l-1-3" />
  </Icon>
)

export const IcoHelp = () => (
  <Icon>
    <circle cx="12" cy="12" r="9" />
    <path d="M9.5 9a2.5 2.5 0 0 1 5 0c0 2-2.5 2-2.5 4" />
    <path d="M12 17h.01" />
  </Icon>
)

export const IcoInfo = () => (
  <Icon>
    <circle cx="12" cy="12" r="9" />
    <path d="M12 10v6" />
    <path d="M12 7h.01" />
  </Icon>
)

export const IcoChartBars = () => (
  <Icon>
    <path d="M5 17h14" />
    <rect x="7" y="9" width="1" height="7" rx="1" />
    <rect x="11" y="5" width="1" height="12" rx="1" />
    <rect x="15" y="8" width="1" height="9" rx="1" />
  </Icon>
)

export const IcoTag = () => (
  <Icon>
    <path d="M3 12l9 9 9-9V3H12z" />
    <circle cx="16" cy="8" r="1.5" fill="currentColor" />
  </Icon>
)

export const IcoRobot = () => (
  <Icon>
    <rect x="6" y="8" width="12" height="10" rx="2" />
    <path d="M10 8V6" />
    <path d="M14 8V6" />
    <circle cx="10" cy="13" r="1" fill="currentColor" />
    <circle cx="14" cy="13" r="1" fill="currentColor" />
    <path d="M9 18v2" />
    <path d="M15 18v2" />
  </Icon>
)

export const IcoFilter = () => (
  <Icon>
    <path d="M4 6h16" />
    <path d="M7 12h10" />
    <path d="M10 18h4" />
  </Icon>
)

