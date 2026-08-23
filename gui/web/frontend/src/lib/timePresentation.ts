export function formatTimestamp(value: string | null | undefined): string {
  if (!value) return '—'
  const timestamp = Date.parse(value)
  if (!Number.isFinite(timestamp)) return value
  return new Intl.DateTimeFormat(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(new Date(timestamp))
}

export function formatTimeOnly(value: string | null | undefined): string {
  if (!value) return '—'
  const timestamp = Date.parse(value)
  if (!Number.isFinite(timestamp)) return value
  return new Intl.DateTimeFormat(undefined, {
    hour: '2-digit',
    minute: '2-digit',
  }).format(new Date(timestamp))
}

export function formatRelativeTime(value: string | null | undefined, now = Date.now()): string {
  if (!value) return '—'
  const timestamp = Date.parse(value)
  if (!Number.isFinite(timestamp)) return value
  const deltaSeconds = Math.round((timestamp - now) / 1000)
  const absSeconds = Math.abs(deltaSeconds)
  const formatter = new Intl.RelativeTimeFormat(undefined, { numeric: 'auto' })
  if (absSeconds < 60) return formatter.format(deltaSeconds, 'second')
  const minutes = Math.round(deltaSeconds / 60)
  if (Math.abs(minutes) < 60) return formatter.format(minutes, 'minute')
  const hours = Math.round(deltaSeconds / 3600)
  if (Math.abs(hours) < 24) return formatter.format(hours, 'hour')
  const days = Math.round(deltaSeconds / 86400)
  if (Math.abs(days) < 30) return formatter.format(days, 'day')
  return formatTimestamp(value)
}

export function formatElapsed(start: string | null | undefined, end: string | null | undefined): string {
  if (!start) return '—'
  const startMs = Date.parse(start)
  const endMs = end ? Date.parse(end) : Date.now()
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs) || endMs < startMs) return '—'
  let seconds = Math.round((endMs - startMs) / 1000)
  const hours = Math.floor(seconds / 3600)
  seconds -= hours * 3600
  const minutes = Math.floor(seconds / 60)
  seconds -= minutes * 60
  if (hours > 0) return `${hours}h ${minutes}m`
  if (minutes > 0) return `${minutes}m ${seconds}s`
  return `${seconds}s`
}

export function Timestamp({ value, prefix }: { value: string | null | undefined; prefix?: string }) {
  if (!value) return null
  return `${prefix ? `${prefix} ` : ''}${formatTimestamp(value)}`
}
