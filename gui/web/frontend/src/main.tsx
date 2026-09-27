import './api/installTrainerHttpPolicy'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App'
import HumanLoopTrainerHandoff from './components/miirag/HumanLoopTrainerHandoff'
import TrainerActivityOverlay from './components/trainer/TrainerActivityOverlay'
import 'leaflet/dist/leaflet.css'
import './index.css'
import './trainerStatusMotion.css'
import './training-results-overrides.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <BrowserRouter>
    <App />
    <TrainerActivityOverlay />
    <HumanLoopTrainerHandoff />
  </BrowserRouter>,
)
