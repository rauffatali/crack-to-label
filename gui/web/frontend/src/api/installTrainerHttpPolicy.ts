import axios from 'axios'

const TRAINER_TIMEOUT_MS = 5 * 60_000
const originalCreate = axios.create.bind(axios)

// Trainer operations can legitimately take longer on CPU-only machines when
// they vectorize masks, hash checkpoints, or inspect large snapshots. Keep the
// normal API timeout unchanged for the rest of the application and only raise
// the budget for /trainer/* requests created through the shared Axios client.
axios.create = ((config) => {
  const instance = originalCreate(config)
  instance.interceptors.request.use((request) => {
    if (typeof request.url === 'string' && request.url.startsWith('/trainer/')) {
      request.timeout = Math.max(Number(request.timeout ?? 0), TRAINER_TIMEOUT_MS)
    }
    return request
  })
  return instance
}) as typeof axios.create
