/// <reference types="vite/client" />
import { api } from '../api/client'
import { fromBackend, useStore } from '../store'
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

type Geometry = ReturnType<typeof geometry>
type PendingTile = { url: string; pending: true }
export type TileValue = Tile | PendingTile | 'error' | null
type Listener = (value: TileValue) => void
type WarmTile = { geometry: Geometry; blob: Blob; weight: number }

// Retain compressed bytes and exact display geometry, never object URLs.
// The active page owns its URLs; a closed gallery has zero live URLs.
const WARM_LIMIT = 32 * 1024 * 1024
const WARM_COUNT = 128
const warm = new Map<string, WarmTile>()
let warmBytes = 0
let warmEpoch = 0
function clearWarm() {
  warm.clear()
  warmBytes = 0
  warmEpoch++
}
const unsubscribe = useStore.subscribe((state, previous) => {
  if (state.datasetVersion !== previous.datasetVersion ||
      state.reviewGeneration !== previous.reviewGeneration ||
      state.labels !== previous.labels ||
      (state.reviewStatus !== previous.reviewStatus &&
        ['idle', 'loading', 'error'].includes(state.reviewStatus))) clearWarm()
})
if (import.meta.hot) import.meta.hot.dispose(unsubscribe)

function getWarm(token: string) {
  const found = warm.get(token)
  if (found) {
    warm.delete(token)
    warm.set(token, found)
  }
  return found
}
function putWarm(token: string, data: Geometry, blob: Blob) {
  // Approximate JS geometry retention conservatively; also cap entry count.
  const weight = blob.size + 256 + data.shapes.reduce(
    (n, s) => n + 192 + 2 * (s.label.length + (s.points?.length ?? 0)), 0
  )
  if (weight > WARM_LIMIT) return
  const existing = warm.get(token)
  if (existing) { warmBytes -= existing.weight; warm.delete(token) }
  while (warm.size && (warmBytes + weight > WARM_LIMIT || warm.size >= WARM_COUNT)) {
    const oldest = warm.keys().next().value!
    warmBytes -= warm.get(oldest)!.weight
    warm.delete(oldest)
  }
  warm.set(token, { geometry: data, blob, weight })
  warmBytes += weight
}

interface Entry {
  image: ImageInfo
  token: string
  mounts: number
  listeners: Set<Listener>
  priority: Map<Listener, number>
  geometry?: Geometry
  blob?: Blob
  url?: string
  controller?: AbortController
  value: Tile | 'error' | null
}

// One entry per mounted image, shared by pins and the current page.
export class TilePool {
  private entries = new Map<string, Entry>()
  private active = 0
  private scheduled = false

  constructor(private labels: string[], private version: number) {}

  private publish(entry: Entry) {
    const value = entry.value ?? (entry.url ? { url: entry.url, pending: true as const } : null)
    entry.listeners.forEach(listen => listen(value))
  }

  observe(image: ImageInfo, token: string, listen: Listener) {
    const entry: Entry = this.entries.get(token) ?? {
      image, token, mounts: 0, listeners: new Set(), priority: new Map(), value: null
    }
    entry.mounts++
    this.entries.set(token, entry)
    let disposed = false
    const observer = new IntersectionObserver(changes => {
      if (disposed) return
      const change = changes[changes.length - 1]
      if (change.isIntersecting) {
        entry.listeners.add(listen)
        const rect = change.boundingClientRect
        const visible = rect.bottom > 0 && rect.top < window.innerHeight
        entry.priority.set(listen, visible ? Math.max(0, rect.top) : 100000 + Math.abs(rect.top))
        this.publish(entry)
        if (!this.scheduled) {
          this.scheduled = true
          requestAnimationFrame(() => { this.scheduled = false; this.pump() })
        }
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
        this.release(entry)
      }
    } }
  }

  private release(entry: Entry) {
    if (entry.url) URL.revokeObjectURL(entry.url)
    entry.url = undefined
    entry.blob = undefined
    entry.geometry = undefined
  }

  private leave(entry: Entry, listen: Listener) {
    entry.listeners.delete(listen)
    entry.priority.delete(listen)
    if (!entry.listeners.size) entry.controller?.abort()
  }

  retry(token: string) {
    const entry = this.entries.get(token)
    if (!entry || entry.value !== 'error') return
    entry.value = null
    this.publish(entry)
    this.pump()
  }

  private pump() {
    const state = useStore.getState()
    if (state.datasetVersion !== this.version ||
        !['ready', 'refreshing'].includes(state.reviewStatus)) return
    const entries = [...this.entries.values()]
      .filter(e => !e.value && !e.controller && e.listeners.size &&
        state.reviewIndexByImageId[e.image.id]?.review_token === e.token)
      .sort((a, b) => Math.min(...a.priority.values()) - Math.min(...b.priority.values()))
    for (const entry of entries) {
      if (this.active >= 4) return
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
    const epoch = warmEpoch
    const current = () => {
      const state = useStore.getState()
      return !signal.aborted && warmEpoch === epoch && state.datasetVersion === this.version &&
        state.reviewIndexByImageId[image.id]?.review_token === token &&
        ['ready', 'refreshing'].includes(state.reviewStatus)
    }
    let url: string | undefined
    try {
      const cached = getWarm(token)
      if (cached) {
        if (!entry.url) entry.url = URL.createObjectURL(cached.blob)
        entry.geometry = cached.geometry
        entry.blob = cached.blob
      } else {
        if (!entry.url) {
          const blob = await api.getReviewThumbnail(image.id, token, 768, signal)
          if (!current()) return
          const media = new Image()
          media.src = url = URL.createObjectURL(blob)
          await media.decode()
          if (!current()) return
          entry.url = url
          entry.blob = blob
          url = undefined
          // Display pixels promptly, but do not present incomplete overlays as final.
          this.publish(entry)
        }
        const preview = await api.getReviewPreview(image, token, signal)
        if (!current()) return
        entry.geometry = geometry(preview, this.labels)
        if (!current()) return
      }
      if (!current() || !entry.geometry || !entry.blob || !entry.url) return
      entry.value = { ...entry.geometry, url: entry.url }
      putWarm(token, entry.geometry, entry.blob)
    } catch {
      if (!current()) return
      this.release(entry)
      entry.value = 'error'
    } finally {
      if (url) URL.revokeObjectURL(url)
    }
    this.publish(entry)
  }
}
