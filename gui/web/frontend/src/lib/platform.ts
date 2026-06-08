const platform =
  typeof navigator !== 'undefined'
    ? `${(navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ?? navigator.platform ?? navigator.userAgent ?? ''}`.toLowerCase()
    : ''

export const IS_MACOS = /mac|iphone|ipad|ipod/.test(platform)
export const PRIMARY_MODIFIER_LABEL = IS_MACOS ? 'Cmd' : 'Ctrl'

export function formatShortcutLabel(label: string): string {
  if (!IS_MACOS) return label
  return label.replace(/\bCtrl\b/g, 'Cmd').replace(/\bControl\b/g, 'Cmd')
}

export function isPrimaryModifierActive(modifiers: { ctrlKey: boolean; metaKey: boolean }): boolean {
  return IS_MACOS ? modifiers.metaKey : modifiers.ctrlKey
}
