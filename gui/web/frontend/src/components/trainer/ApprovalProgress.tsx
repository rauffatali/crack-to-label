export interface ApprovalProgressState {
  kind: 'approve' | 'revoke'
  total: number
  completed: number
  failed: number
  refreshing?: boolean
}

export default function ApprovalProgress({ state }: { state: ApprovalProgressState }) {
  const {kind,total,completed,failed,refreshing}=state
  const processed=Math.min(total,completed+failed)
  const label=kind==='approve'?'Approval progress':'Revocation progress'
  return <div role="region" aria-label={label} className="mt-3 space-y-2 rounded-md border border-gray-700 bg-gray-900/35 p-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <p role="status" className="text-sm text-gray-300">{refreshing?'Refreshing training readiness...':kind==='approve'?'Approving reviewed annotations...':'Revoking approvals...'}</p>
      <span className="text-xs tabular-nums text-gray-300">{processed.toLocaleString()} / {total.toLocaleString()} images</span>
    </div>
    <progress aria-label={label} className="h-1.5 w-full accent-blue-500" max={Math.max(1,total)} value={processed}/>
    <p className="text-xs tabular-nums text-gray-400">{completed.toLocaleString()} {kind==='approve'?'approved':'revoked'}{failed>0&&<span className="text-amber-300"> · {failed.toLocaleString()} failed</span>}</p>
  </div>
}
