import { api } from '../api/client'
import { fromBackend } from '../store'
import type { ImageInfo } from '../types'

export const PAGE_SIZE = 48
export const MAX_PINS = 4
type Preview = Awaited<ReturnType<typeof api.getReviewPreview>>
type Bounds = { x1: number; y1: number; x2: number; y2: number }
type Shape = Bounds & { label: string; points?: string }
export type Tile = { width: number; height: number; shapes: Shape[]; url: string }

export function geometry({ detail: { width, height }, annotations }: Preview, labels: string[]) {
  const { boxes, polygons } = fromBackend(annotations, labels)
  const shapes: Shape[] = []
  const valid = (x: number, y: number) => Number.isFinite(x) && Number.isFinite(y)
    && x >= 0 && x <= width && y >= 0 && y <= height
  for (const { x1, y1, x2, y2, label } of boxes) {
    if (!valid(x1, y1) || !valid(x2, y2) || x1 === x2 || y1 === y2) continue
    shapes.push({ label, x1: Math.min(x1, x2), y1: Math.min(y1, y2), x2: Math.max(x1, x2), y2: Math.max(y1, y2) })
  }
  for (const { label, points } of polygons) {
    if (points.length < 3 || !points.every(p => Array.isArray(p) && valid(p[0], p[1]))) continue
    let x1 = width, y1 = height, x2 = 0, y2 = 0, area = 0
    let [px, py] = points[points.length - 1]
    for (const [x, y] of points) {
      x1 = Math.min(x1, x)
      y1 = Math.min(y1, y)
      x2 = Math.max(x2, x)
      y2 = Math.max(y2, y)
      area += px * y - x * py
      px = x
      py = y
    }
    if (area) shapes.push({ label, x1, y1, x2, y2, points: points.map(([x, y]) => x + ',' + y).join(' ') })
  }
  return { width, height, shapes }
}

// Padded union adapted from azaazaz's Compare View (PR #46).
export function viewBox({ width, height }: Tile, targets: Shape[]) {
  if (!targets.length) return [0, 0, width, height]
  let left = width, top = height, right = 0, bottom = 0
  for (const { x1, y1, x2, y2 } of targets) {
    left = Math.min(x1, left)
    top = Math.min(y1, top)
    right = Math.max(x2, right)
    bottom = Math.max(y2, bottom)
  }
  const pad = Math.max(right - left, bottom - top, 32) * 0.15
  left = Math.max(0, left - pad)
  top = Math.max(0, top - pad)
  return [left, top, Math.min(width, right + pad) - left, Math.min(height, bottom + pad) - top]
}

type Listener = (value: Tile | 'error' | null) => void
interface Entry {
  image: ImageInfo
  token: string
  mounts: number
  listeners: Set<Listener>
  geometry?: ReturnType<typeof geometry>
  controller?: AbortController
  value: Tile | 'error' | null
}

// One entry per mounted image, shared by pins and the current page.
// Each worker performs metadata, thumbnail and decode sequentially.
export class TilePool {
  private entries = new Map<string, Entry>()
  private active = 0

  constructor(private labels: string[]) {}

  observe(image: ImageInfo, token: string, listen: Listener) {
    const entry: Entry = this.entries.get(token) ?? { image, token, mounts: 0, listeners: new Set(), value: null }
    entry.mounts++
    this.entries.set(token, entry)
    let disposed = false
    const observer = new IntersectionObserver(changes => {
      if (disposed) return
      if (changes[changes.length - 1].isIntersecting) {
        entry.listeners.add(listen)
        listen(entry.value)
        this.pump()
      } else {
        this.leave(entry, listen)
      }
    }, { rootMargin: '160px' })
    return { observer, dispose: () => {
      disposed = true
      observer.disconnect()
      this.leave(entry, listen)
      if (--entry.mounts === 0) {
        this.entries.delete(token)
        if (entry.value && entry.value !== 'error') URL.revokeObjectURL(entry.value.url)
      }
    } }
  }

  private leave(entry: Entry, listen: Listener) {
    entry.listeners.delete(listen)
    if (!entry.listeners.size) {
      entry.controller?.abort()
      entry.controller = undefined
    }
  }

  retry(token: string) {
    const entry = this.entries.get(token)
    if (!entry || entry.value !== 'error') return
    entry.value = null
    entry.listeners.forEach(listen => listen(null))
    this.pump()
  }

  private pump() {
    for (const entry of this.entries.values()) {
      if (this.active >= 4) return
      if (entry.value || entry.controller || !entry.listeners.size) continue
      const controller = entry.controller = new AbortController()
      this.active++
      void this.load(entry, controller.signal).finally(() => {
        if (entry.controller === controller) entry.controller = undefined
        this.active--
        this.pump()
      })
    }
  }

  private async load(entry: Entry, signal: AbortSignal) {
    const { image, token } = entry
    let url: string | undefined
    try {
      const data = entry.geometry ?? geometry(await api.getReviewPreview(image, token, signal), this.labels)
      if (signal.aborted) return
      entry.geometry = data
      const blob = await api.getReviewThumbnail(image.id, token, 768, signal)
      if (signal.aborted) return
      const media = new Image()
      media.src = url = URL.createObjectURL(blob)
      await media.decode()
      if (signal.aborted) return
      entry.value = { ...data, url }
      url = undefined
    } catch {
      if (signal.aborted) return
      entry.value = 'error'
    } finally {
      if (url) URL.revokeObjectURL(url)
    }
    entry.listeners.forEach(listen => listen(entry.value))
  }
}
