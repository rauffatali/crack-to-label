import { useMemo, useState } from 'react'
import type { TrainerCandidate } from '../../api/client'

type Role = 'train' | 'validation' | 'selected'
type Filter = 'all' | Role

const roles = [
  { key: 'train', label: 'Training', color: 'bg-blue-500', text: 'text-blue-200' },
  { key: 'validation', label: 'Validation', color: 'bg-teal-500', text: 'text-teal-200' },
  { key: 'selected', label: 'Unassigned', color: 'bg-gray-600', text: 'text-gray-300' },
] as const
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })
const PAGE_SIZE = 20
const format = (n: number) => n.toLocaleString()

export default function SplitMembershipReview({ rows, split, disabled, onChange }: {
  rows: TrainerCandidate[]
  split: Record<string, Role | ''>
  disabled: boolean
  onChange: (id: string, role: Role) => void
}) {
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)
  const roleOf = (row: TrainerCandidate): Role => split[row.stable_image_id] || 'selected'
  const counts = useMemo(() => {
    const result = { train: 0, validation: 0, selected: 0 }
    for (const row of rows) result[split[row.stable_image_id] || 'selected']++
    return result
  }, [rows, split])
  const sorted = useMemo(() => [...rows].sort((a,b) =>
    collator.compare(a.normalized_rel_path,b.normalized_rel_path) ||
    a.stable_image_id.localeCompare(b.stable_image_id)), [rows])
  const search = query.trim().toLowerCase()
  const matching = sorted.filter(row => (filter === 'all' || roleOf(row) === filter) &&
    (!search || row.normalized_rel_path.toLowerCase().includes(search)))
  const pages = Math.max(1, Math.ceil(matching.length / PAGE_SIZE))
  const current = Math.min(page, pages - 1)
  const offset = current * PAGE_SIZE
  const frozen = rows.some(row => Boolean(row.partition_role))

  return <div className="rounded-md border border-gray-700 bg-gray-900/30">
    <div className="space-y-3 p-3">
      <div className="grid grid-cols-3 gap-3">
        {roles.map(role => <div key={role.key}>
          <div className="flex items-center gap-1.5 text-xs text-gray-400">
            <span aria-hidden="true" className={'h-2 w-2 shrink-0 rounded-full '+role.color}/>{role.label}
          </div>
          <div className={'mt-1 text-lg font-semibold tabular-nums '+role.text}>{format(counts[role.key])}
            <span className="ml-1.5 text-xs font-normal text-gray-400">{rows.length ? Math.round(counts[role.key]/rows.length*100) : 0}%</span>
          </div>
        </div>)}
      </div>
      <div role="img" aria-label={roles.map(role => role.label + ' ' + counts[role.key]).join(', ')}
        className="flex h-2 overflow-hidden rounded-full bg-gray-700">
        {roles.map(role => <div key={role.key} className={role.color}
          style={{ width: rows.length ? counts[role.key]/rows.length*100+'%' : '0%' }}/>)}
      </div>
      <div className="text-xs text-gray-400">{format(rows.length)} selected images. {frozen ? 'Frozen partition assignments are locked.' : 'Review or adjust membership below. Test images are not included.'}</div>
    </div>
    <details className="border-t border-gray-700">
      <summary className="cursor-pointer px-3 py-2.5 text-sm font-medium text-gray-200">Review split membership</summary>
      <section aria-label="Split membership" className="min-w-0 space-y-3 px-3 pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1" role="group" aria-label="Filter split membership">
            {[{key:'all' as const,label:'All',count:rows.length}, ...roles.map(role=>({
              key:role.key,label:role.label,count:counts[role.key]}))].map(item =>
              <button key={item.key} type="button" aria-pressed={filter===item.key}
                className={'rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors '+
                  (filter===item.key?'bg-blue-950/60 text-blue-200 ring-1 ring-blue-500/50':'text-gray-400 hover:bg-gray-800 hover:text-gray-200')}
                onClick={()=>{setFilter(item.key);setPage(0)}}>{item.label} <span className="ml-1 tabular-nums">{format(item.count)}</span></button>)}
          </div>
          <input type="search" aria-label="Search split images" placeholder="Search image name or path"
            className="input-sm w-full sm:w-64" value={query}
            onChange={event=>{setQuery(event.target.value);setPage(0)}}/>
        </div>
        <div className="max-h-[min(40vh,24rem)] overflow-auto rounded-md border border-gray-700" tabIndex={0} aria-label="Split membership rows">
          <table className="w-full table-fixed text-left text-xs">
            <thead className="sticky top-0 z-10 bg-gray-800 text-gray-300">
              <tr><th scope="col" className="px-3 py-2 font-medium">Image</th>
                <th scope="col" className="w-[7.5rem] px-2 py-2 font-medium sm:w-40">Assigned split</th></tr>
            </thead>
            <tbody className="divide-y divide-gray-800">
              {matching.slice(offset,offset+PAGE_SIZE).map(row=>{
                const role=roleOf(row)
                const path=row.normalized_rel_path.replace(/\\/g,'/')
                const slash=path.lastIndexOf('/')
                const filename=path.slice(slash+1)
                const folder=path.slice(0,slash+1)
                const tone=role==='train'?'text-blue-200 border-blue-800/70 bg-blue-950/25':
                  role==='validation'?'text-teal-200 border-teal-800/70 bg-teal-950/25':'text-gray-300 border-gray-600 bg-gray-800'
                return <tr key={row.stable_image_id} className="hover:bg-gray-800/40">
                  <td className="min-w-0 px-3 py-1.5" title={path}>
                    <span className="break-all font-medium text-gray-100">{filename}</span>
                    {folder && <span className="ml-2 break-all text-gray-400">{folder}</span>}
                  </td>
                  <td className="px-2 py-1.5">
                    <select aria-label={row.normalized_rel_path} value={role}
                      className={'w-full min-w-0 rounded border px-2 py-1 text-xs focus:outline-none focus:ring-1 focus:ring-blue-500 disabled:cursor-not-allowed '+tone}
                      disabled={disabled || Boolean(row.partition_role)}
                      title={row.partition_role?'Frozen partition assignment':undefined}
                      onChange={event=>onChange(row.stable_image_id,event.target.value as Role)}>
                      <option value="selected">Unassigned</option><option value="train">Training</option><option value="validation">Validation</option>
                    </select>
                  </td>
                </tr>
              })}
            </tbody>
          </table>
          {!matching.length && <p className="px-3 py-5 text-center text-sm text-gray-400">No images match this filter.</p>}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-gray-400">
          <span aria-live="polite">{matching.length ? 'Showing '+format(offset+1)+'-'+format(Math.min(offset+PAGE_SIZE,matching.length))+' of '+format(matching.length)+' images':'0 matching images'}</span>
          <div className="flex items-center gap-2">
            <button type="button" aria-label="Previous split page" className="btn-secondary px-2 py-1 text-xs"
              disabled={current===0} onClick={()=>setPage(current-1)}>Previous</button>
            <span className="tabular-nums">{current+1} / {pages}</span>
            <button type="button" aria-label="Next split page" className="btn-secondary px-2 py-1 text-xs"
              disabled={current>=pages-1} onClick={()=>setPage(current+1)}>Next</button>
          </div>
        </div>
      </section>
    </details>
  </div>
}
