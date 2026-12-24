// The recording session list for the Playwright mock: GET /api/v2/recording/sessions
// (backend/src/api/routers/recording.py), which the ops page reads. By default it answers what a
// fresh Pi answers: no session recorded. A spec sets `sessions` to the list the backend holds.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

export class MockRecording implements MockFeature {
  public sessions: Record<string, unknown>[] = []

  handle(method: HttpMethod, pathname: string): MockAnswer | null {
    if (method === 'GET' && pathname === '/api/v2/recording/sessions') {
      return {
        status: 200,
        payload: { sessions: this.sessions, total_count: this.sessions.length },
      }
    }
    return null
  }
}
