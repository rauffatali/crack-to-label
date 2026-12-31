import { Link } from 'react-router-dom'
import { IcoArrowLeft } from './icons/Icons'

export default function AnnotatorLink() {
  return (
    <Link to="/annotate" className="btn-secondary text-sm py-1.5 px-3">
      <IcoArrowLeft size={14} />
      <span>Annotator</span>
    </Link>
  )
}
