import MiiragOperationsPanel from '../components/miirag/MiiragOperationsPanel'
import MiiragSettingsPage from './MiiragSettingsPage'

export default function MiiragPage() {
  return (
    <div className="relative">
      <MiiragSettingsPage />
      <MiiragOperationsPanel />
    </div>
  )
}
