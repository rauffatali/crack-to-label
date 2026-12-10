import { useEffect, useRef, useState } from 'react'

export type EpochPoint = { epoch: number } & Partial<Record<string, number>>

export type ChartSeries = { key: string; label: string; strokeClass: string; dotClass: string }

const colors = [
  ['stroke-blue-400', 'bg-blue-400'], ['stroke-emerald-400', 'bg-emerald-400'],
  ['stroke-amber-400', 'bg-amber-400'], ['stroke-violet-400', 'bg-violet-400'],
  ['stroke-rose-400', 'bg-rose-400'],
]
export function chartSeries(items: [string, string][]): ChartSeries[] {
  return items.map(([key,label], index) => ({ key, label, strokeClass: colors[index][0], dotClass: colors[index][1] }))
}
export default function TrainingLineChart({
  title,
  description,
  points,
  series,
  fixedRange,
  bestEpoch,
  emptyMessage = 'Waiting for the first fitted epoch.',
}: {
  title: string
  description: string
  points: EpochPoint[]
  series: ChartSeries[]
  fixedRange?: [number, number]
  bestEpoch?: number
  emptyMessage?: string
}) {
  const frame=useRef<HTMLDivElement>(null)
  const [width,setWidth]=useState(640)
  useEffect(()=>{
    if(!frame.current)return
    const observer=new ResizeObserver(([entry])=>{
      if(entry.contentRect.width>0)setWidth(Math.max(240,Math.floor(entry.contentRect.width)))
    })
    observer.observe(frame.current)
    return()=>observer.disconnect()
  },[])
  const height = 220
  const left = 68
  const right = 18
  const top = 18
  const bottom = 34
  const plotWidth = width - left - right
  const plotHeight = height - top - bottom
  const values = points.flatMap((point) => (
    series
      .map((item) => point[item.key])
      .filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
  ))

  if (points.length === 0 || values.length === 0) {
    return (
      <div ref={frame} className="min-w-0 rounded border border-gray-700 bg-gray-900/30 p-3">
        <h4 className="text-sm font-semibold text-gray-200">{title}</h4>
        <p className="mt-1 text-xs text-gray-500">{emptyMessage}</p>
      </div>
    )
  }

  let minValue = fixedRange?.[0] ?? Math.min(...values)
  let maxValue = fixedRange?.[1] ?? Math.max(...values)
  if (!fixedRange && minValue === maxValue) {
    const padding = Math.abs(minValue) > 0 ? Math.abs(minValue) * 0.05 : 0.05
    minValue -= padding
    maxValue += padding
  }
  const minEpoch = points[0].epoch
  const maxEpoch = points[points.length - 1].epoch
  const epochSpan = Math.max(1, maxEpoch - minEpoch)
  const valueSpan = maxValue - minValue

  const x = (epoch: number) => minEpoch === maxEpoch ? left + plotWidth / 2 : left + ((epoch - minEpoch) / epochSpan) * plotWidth
  const y = (value: number) => top + ((maxValue - value) / valueSpan) * plotHeight
  const pathFor = (key: string) => {
    let previous: number | null = null
    return points.map(point => {
      const value = point[key]
      if (typeof value !== 'number' || !Number.isFinite(value)) { previous = null; return '' }
      const command = previous === point.epoch - 1 ? 'L' : 'M'
      previous = point.epoch
      return `${command} ${x(point.epoch).toFixed(2)} ${y(value).toFixed(2)}`
    }).join(' ')
  }

  return (
    <div ref={frame} className="min-w-0 rounded border border-gray-700 bg-gray-900/30 p-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h4 className="text-sm font-semibold text-gray-200">{title}</h4>
          <p className="mt-0.5 text-xs text-gray-500">{description}</p>
        </div>
        <div className="flex flex-wrap gap-3 text-xs text-gray-400">
          {series.map((item) => (
            <span key={item.key} className="inline-flex items-center gap-1.5">
              <span className={`h-2 w-2 rounded-full ${item.dotClass}`} />
              {item.label}
            </span>
          ))}
        </div>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="mt-3 h-56 w-full"
        role="img"
        aria-label={`${title}. ${description}. ${series.map(item=>item.label).join(', ')}`}
      >
        {[0, 0.5, 1].map((fraction) => {
          const gridY = top + fraction * plotHeight
          const gridValue = maxValue - fraction * valueSpan
          return (
            <g key={fraction}>
              <line x1={left} x2={width - right} y1={gridY} y2={gridY} className="stroke-gray-800" strokeWidth="1" />
              <text x={left - 7} y={gridY + 4} textAnchor="end" className="fill-gray-500 text-[10px]">
                {Number(gridValue.toPrecision(4)).toString()}
              </text>
            </g>
          )
        })}
        <line x1={left} x2={width - right} y1={height - bottom} y2={height - bottom} className="stroke-gray-700" strokeWidth="1" />
        {bestEpoch !== undefined && bestEpoch >= minEpoch && bestEpoch <= maxEpoch && <g>
          <line x1={x(bestEpoch)} x2={x(bestEpoch)} y1={top} y2={height-bottom} strokeDasharray="4 4" className="stroke-gray-400" />
          <title>Best checkpoint: epoch {bestEpoch}</title>
        </g>}
        {series.map((item) => (
          <g key={item.key}>
            <path d={pathFor(item.key)} fill="none" className={item.strokeClass} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            {points.map((point) => {
              const value = point[item.key]
              if (typeof value !== 'number' || !Number.isFinite(value)) return null
              return (
                <circle
                  key={`${item.key}-${point.epoch}`}
                  cx={x(point.epoch)}
                  cy={y(value)}
                  r="3"
                  className={`${item.strokeClass} fill-gray-950`}
                  strokeWidth="2"
                ><title>{item.label} · Epoch {point.epoch}: {Number(value.toPrecision(6))}</title></circle>
              )
            })}
          </g>
        ))}
        <text x={left} y={height - 10} className="fill-gray-500 text-[10px]">Epoch {minEpoch}</text>
        <text x={width - right} y={height - 10} textAnchor="end" className="fill-gray-500 text-[10px]">Epoch {maxEpoch}</text>
      </svg>
    </div>
  )
}
