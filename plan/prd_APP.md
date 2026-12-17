# AIView Frontend — Product Requirements Document

| | |
|---|---|
| **Scope** | Web frontend only (User + HRD experiences) |
| **Version** | 1.0 (Draft) |
| **Date** | 17 December 2026 |
| **Out of scope** | AI model, training, backend internals (treated as a finished service behind an API) |

---

## 1. Overview

AIView is a web app where people upload interview videos and receive a Big Five (OCEAN) personality profile plus Top-N job recommendations (Person-Job Fit). The AI engine is complete. This document defines **what the frontend must build and how it must behave**.

The frontend serves two audiences in one codebase:

| Role | Purpose |
|---|---|
| **User (Candidate)** | Self-assessment: upload own videos, view personality results and career recommendations |
| **HRD** | Bulk screening: upload many candidate videos, track progress, compare candidates, evaluate fit to a job position |

**Core frontend concern:** uploads are processed asynchronously by a **queue and workers**. The UI must make that invisible-but-trustworthy: instant upload feedback, live per-video status, and graceful handling of partial failures.

### 1.1 Goals
1. Multi-file upload with clear per-file progress and validation.
2. Real-time status for every video/batch (Queued → Processing → Done/Failed) without page refresh.
3. Clear, non-technical result presentation (OCEAN, Likert labels, Top-N jobs).
4. An efficient HRD workspace: batches, candidate table, compare, export.
5. Accessible, responsive, bilingual (ID/EN).

### 1.2 Non-Goals
- No video recording in-browser (upload only) in v1.
- No auto hire/reject UI. HR tags are manual only.
- No native mobile app (responsive web only).
- No admin console in v1 (unless listed in Phase 3).

### 1.3 Success Metrics
| Metric | Target |
|---|---|
| Upload flow completion (start → submit) | ≥ 85% |
| Time to first feedback after dropping files | < 1 s |
| Status update latency (server event → UI) | < 2 s |
| Lighthouse (Performance / Accessibility) | ≥ 90 / ≥ 95 |
| HR: time from batch submit to first reviewed candidate | < 5 min for 20 videos |

---

## 2. Users and Key Journeys

### 2.1 User (Candidate)
1. Sign up/login → Upload 1–N videos → watch status → open result → download PDF.
2. Return later → History → compare results across videos.

### 2.2 HRD
1. Login → Create Job Position → Create Batch → Upload many videos + candidate info.
2. Monitor batch progress → review candidates as results arrive.
3. Sort by fit → compare shortlisted → add notes/tags → export.

---

## 3. Information Architecture and Routes

```
/                         Landing (public)
/login  /register  /forgot-password  /verify-email
/consent                  Privacy & consent info (public)
/how-it-works             Limitations / methodology (public)

/app                      Redirects by role
  USER
  /app/upload             Multi-upload
  /app/videos             My videos (list + status)
  /app/videos/:id         Result detail
  /app/history            Compare across videos
  /app/settings           Profile, language, data deletion

  HRD
  /hr                     HR dashboard (overview)
  /hr/positions           Job positions list
  /hr/positions/new|:id   Create/edit position
  /hr/batches             Batches list
  /hr/batches/new         Create batch + upload
  /hr/batches/:id         Batch detail (progress + candidate table)
  /hr/candidates/:videoId Candidate detail
  /hr/compare?ids=a,b,c   Compare view
  /hr/team                Members & roles
  /hr/settings            Org settings (retention, language)
```

**Route guards:** unauthenticated → `/login`; role mismatch → role home; unverified email → `/verify-email`.

---

## 4. Global UI Requirements

### 4.1 Layout
- **Public pages:** top nav (Logo, How it works, Login/Register, language switch).
- **App shell:** left sidebar (collapsible on tablet, bottom tab bar on mobile) + top bar (notifications bell, language, profile menu).
- **Global upload tray:** a persistent, minimizable panel (bottom-right) showing active uploads/jobs so users can navigate while files upload or process.

### 4.2 Design System
- Component library: shadcn/ui or equivalent headless components + Tailwind.
- Tokens: color, spacing, radius, typography defined once; light and dark themes.
- Status colors (never rely on color alone; always icon + text):

| Status | Color | Icon |
|---|---|---|
| Uploading | Blue | Arrow up |
| Queued | Gray | Clock |
| Processing | Amber | Spinner |
| Completed | Green | Check |
| Failed | Red | Alert |
| Cancelled | Muted | X |

- Trait colors (consistent across all charts): one fixed color per O, C, E, A, N.

### 4.3 Responsive Breakpoints
Mobile < 640px, Tablet 640–1024px, Desktop > 1024px. Candidate table collapses to cards on mobile.

### 4.4 Internationalization
- Languages: **Indonesian (default)** and **English**. All copy via i18n keys; no hardcoded strings.
- Numbers/dates localized.

### 4.5 Accessibility (WCAG 2.1 AA)
- Full keyboard operation (dropzone, table, dialogs, compare).
- Visible focus, ARIA live regions for status changes ("3 of 10 videos completed").
- Charts have text/table alternatives.
- Contrast ≥ 4.5:1; respects `prefers-reduced-motion`.

### 4.6 Persistent Disclaimer
Result and export surfaces must show: *"Estimasi kepribadian berbasis kesan pertama (apparent personality). Bukan diagnosis psikologis. Hanya sebagai pendukung keputusan."* (EN variant provided). HR screens additionally: *"Keputusan akhir harus dibuat oleh manusia."*

---

## 5. Feature Requirements by Screen

### 5.1 Authentication
**Screens:** Register, Login, Forgot/Reset Password, Verify Email.

- Register: name, email, password, **account type** (Candidate / HR). HR also enters organization name.
- Inline validation, password strength meter, show/hide password.
- Optional "Continue with Google".
- Errors are specific but safe (no account enumeration on login/reset).
- Session: access token in memory, refresh via httpOnly cookie; auto-logout with friendly message on expiry.

### 5.2 Consent Gate
- Shown before first upload (User) and on batch creation (HR, per batch).
- Content: what is processed (face, voice), purpose, retention, who can view, right to delete.
- Checkbox required to enable the upload button. Consent timestamp/version sent to API.
- HR batch: separate acknowledgment that HR has obtained candidates' consent.

### 5.3 Upload Page (User) — `/app/upload`
**Dropzone**
- Drag-and-drop + file picker, **multiple files**.
- Accepts `.mp4` (v1). Reject others immediately with reason.

**Client-side validation** (before upload)
| Rule | Behavior |
|---|---|
| Type | Only `.mp4` / `video/mp4` |
| Size | Max per file (config, default 100 MB) |
| Count | Max files per action (config, default 20 User / 100 HR) |
| Duplicates | Warn if same name+size already in list; allow remove |
| Duration | Read via `<video>` metadata; warn if outside recommended ~15 s (does not block unless below min or above max from config) |

**File list (pre-submit)**
- Card/row per file: thumbnail (first frame via canvas), filename, size, duration, validation state, remove button.
- Invalid files shown inline with reason; valid ones can proceed.

**Submit behavior**
1. Request pre-signed URLs for all valid files.
2. Upload files **in parallel** (default concurrency 3, configurable), chunked/resumable where supported.
3. Per-file progress bar, speed/ETA, cancel, retry.
4. On each file's upload success, call "complete" → server enqueues job → UI sets file to **Queued**.
5. One file failing never blocks others.
6. After submit, user can navigate away; global upload tray keeps tracking. Warn on tab close while uploads are in flight (`beforeunload`).

**Empty/Error states**
- No files selected, offline (pause and auto-resume), storage URL expired (re-request URL silently), server quota exceeded (clear message).

### 5.4 My Videos — `/app/videos`
- List with filters (status, date) and search by filename.
- Each row/card: thumbnail, name, uploaded date, status chip, **live updating**, actions (View result, Retry, Cancel, Delete).
- Bulk actions: delete selected, retry failed.
- Processing items show stage label (e.g., "Analyzing…") and queue position if API provides it.
- Empty state: illustration + "Upload your first video" CTA.

### 5.5 Result Detail — `/app/videos/:id`
Displayed only when status = Completed; otherwise shows status screen (queued/processing/failed with reason and actions).

**Sections**
1. **Header:** video player (if raw video retained) or thumbnail, filename, date, model version tag, "visual only" badge if applicable.
2. **OCEAN Profile:**
   - Radar chart (5 axes, 0–1).
   - Bar list with numeric value, Likert label (Rendah / Sedang / Tinggi → Low / Medium / High), and one-sentence plain-language meaning per trait.
   - Tooltip/expand for trait definition.
3. **Job Recommendations (Top-N, default 3):** ranked cards with occupation name, similarity (shown as % or fit bar), and a "why" snippet (top matching traits).
4. **Quality warnings:** banner for flags (low light, multiple faces, no audio, short video).
5. **Limitations note** + link to `/how-it-works`.
6. **Actions:** Download PDF, Delete, Re-upload.

### 5.6 History/Compare (User) — `/app/history`
- Select 2–5 own results → overlay radar + trait table + trend line over time.

### 5.7 Settings (User)
- Profile, password, language/theme, notification preferences, **Delete all my data** (typed confirmation).

---

## 6. HRD Features

### 6.1 HR Dashboard — `/hr`
- KPI cards: active batches, videos processing, completed this week, failed needing attention.
- Recent batches list with progress bars.
- Quick actions: New Batch, New Position.

### 6.2 Job Positions — `/hr/positions`
- List (name, source, created date, #batches using it).
- **Create/Edit position:**
  - Name, description.
  - Profile source: **Pick from occupation catalog** (searchable select; shows OCEAN profile preview) or **Custom target** (five sliders/inputs for O, C, E, A, N).
  - Preview radar of target profile.

### 6.3 Batches List — `/hr/batches`
- Table: name, position, created, total / done / failed, status chip, progress bar.
- Filters: status, position, date. Search by name.

### 6.4 Create Batch + Upload — `/hr/batches/new`
Stepper:
1. **Details:** batch name, target job position (optional), HR consent acknowledgment.
2. **Upload videos:** same dropzone rules as 5.3 (limit 100). Files appear in an editable table.
3. **Candidate info:** per-file **candidate name** (required), email (optional), notes (optional). Inline editing; "Auto-fill name from filename" helper; optional **CSV import** to map filename → candidate data.
4. **Review & Submit:** summary, validation errors listed, Submit.

Same upload engine as User (parallel, resumable, per-file retry). After submit, redirect to Batch Detail with live progress.

### 6.5 Batch Detail — `/hr/batches/:id`
**Header:** batch name, position, overall progress ("37 / 60 done, 2 failed, 21 queued"), actions: Add more videos, Export, Delete batch.

**Progress panel:** segmented progress bar (done / processing / queued / failed), estimated time remaining if API provides it.

**Candidate table** (core screen)
| Column | Notes |
|---|---|
| Select | Checkbox for compare/bulk |
| Candidate | Name, email |
| Status | Live chip |
| O, C, E, A, N | Value with mini bar; sortable |
| Fit score | Similarity to selected position; sortable, default sort desc |
| Top-3 occupations | Compact chips |
| Flags | Quality icons with tooltip |
| Decision | Manual tag: — / Shortlisted / On hold / Rejected |
| Actions | View, Retry (if failed) |

- Filters: status, decision tag, min fit score, trait ranges, has-warnings.
- Sort: any numeric column. Search by name/email.
- **Rows appear/update live** as results arrive (no reload); new completed rows get a subtle highlight; sort order does not jump while the user is hovering/selecting (apply updates on idle or show "N new results — refresh order").
- Row-level states for queued/processing/failed with reason and Retry.
- Bulk actions: set decision tag, retry failed, export selected, compare selected.
- Pagination or virtualized list (target: smooth with 100+ rows).
- Disclaimer banner persistent at top.

### 6.6 Candidate Detail — `/hr/candidates/:videoId`
- Same content as User result page (5.5) plus:
  - **Position fit panel:** fit score vs selected position, radar overlay (candidate vs target), per-trait gap bars (above/below target).
  - Change position dropdown to re-evaluate fit against another position.
  - **HR notes** (rich-text-lite, autosave) and **decision tag** selector.
  - Previous/Next candidate navigation within batch.
  - Activity log (who tagged/exported/viewed).

### 6.7 Compare — `/hr/compare`
- 2–5 candidates side by side: overlaid radar (toggle each), trait table with highest value highlighted per trait, fit scores, Top-3 jobs, notes snippet.
- Shareable URL (IDs in query), access-controlled.
- Export compare view as PDF.

### 6.8 Export
- From batch (CSV, PDF), candidate (PDF), compare (PDF).
- Export runs async if large: button shows "Preparing…" and notifies when ready (download link).
- Every PDF includes the disclaimer and model version.

### 6.9 Team and Org Settings
- Invite members by email, assign role (HR Admin / HR Member), remove.
- Org settings: default language, default data-retention preference (display of server setting), default Top-N.

---

## 7. Real-Time Status and Queue UX

This is the most important behavioral spec of the frontend.

### 7.1 Transport
- **Primary:** Server-Sent Events (or WebSocket) subscription scoped to the user/org.
- **Fallback:** polling every 3 s (back off to 10 s after 2 min; pause when tab hidden).
- Reconnect with exponential backoff; on reconnect, **resync** by refetching current state (do not trust missed events).

### 7.2 Client State Model
```
Upload state (client only):  idle → validating → uploading → uploaded | upload_failed | cancelled
Job state (server):          queued → processing(stage) → completed | failed | dead | cancelled
```
A single `VideoItem` view-model merges both: `{ id, file?, uploadProgress, jobStatus, stage, error, result? }`.

### 7.3 Event Contract (frontend expectations)
```json
{ "type": "job.updated", "videoId": "…", "batchId": "…",
  "status": "processing", "stage": "preprocessing|predicting|fusing|recommending",
  "queuePosition": 12, "updatedAt": "ISO-8601" }

{ "type": "job.completed", "videoId": "…", "batchId": "…" }
{ "type": "job.failed", "videoId": "…", "errorCode": "NO_FACE_DETECTED", "retryable": true }
{ "type": "batch.updated", "batchId": "…", "counts": { "queued": 21, "processing": 2, "completed": 37, "failed": 2 } }
```
- On `job.completed`, the client fetches the result payload (events carry no heavy data).
- Events are idempotent; the client ignores out-of-order older `updatedAt`.

### 7.4 UX Rules
- Status chips update in place with a brief transition; announced via `aria-live="polite"` (throttled to avoid noise in big batches, e.g. summarize every 5 s).
- Show **stage progress** for processing items (4 steps), not a fake percentage.
- Show **queue position** only when provided; otherwise "Waiting in queue".
- Browser notification (opt-in) + in-app toast when a single video or a whole batch finishes.
- Tab title shows activity: `(3) AIView` while jobs are in progress.
- Failed items always show: human-readable reason, whether it is retryable, and a primary action (Retry / Re-upload).

### 7.5 Error Code Mapping (copy shown to users)
| Code | Message | Action |
|---|---|---|
| `NO_FACE_DETECTED` | No face was clearly visible. Use a well-lit video with your face in frame. | Re-upload |
| `NO_AUDIO` | No audio detected. Result uses visual analysis only. | Info (still completes) |
| `VIDEO_CORRUPT` | The file could not be read. | Re-upload |
| `VIDEO_TOO_SHORT` | Video is too short to analyze. | Re-upload |
| `PROCESSING_TIMEOUT` / `WORKER_ERROR` | Something went wrong on our side. | Retry |
| `QUOTA_EXCEEDED` | Upload limit reached. | Info/contact |
| `UNKNOWN` | Unexpected error. | Retry + support link |

---

## 8. Data Visualization Specs

| Chart | Where | Spec |
|---|---|---|
| Radar (OCEAN) | Result, Compare, Position | 5 axes, range 0–1, fixed trait order O-C-E-A-N, labeled ticks at 0.25 steps, table alternative |
| Trait bars | Result, Table | Value + Likert label, color by trait |
| Overlay radar | Candidate vs target, Compare | Up to 5 series, toggle legend, distinguishable colors + line styles |
| Gap bars | Candidate detail | Diverging bars around target (± delta) |
| Segmented progress | Batch | Done/processing/queued/failed with counts |
| Trend line | History | Trait values over time per video |

**Likert display:** Low (1), Medium (2), High (3) — always shown with text, not just color.
**Fit score display:** similarity 0–1 shown as percentage; tooltip clarifies it measures profile similarity, not hiring suitability.

---

## 9. Frontend API Contract (consumed)

The frontend assumes these endpoints; shapes may be adapted with the backend team.

| Method | Endpoint | Used for |
|---|---|---|
| POST | `/auth/register` · `/auth/login` · `/auth/refresh` · `/auth/logout` | Auth |
| POST | `/uploads/presign` | Body: files[{name,size,type}] → presigned URLs |
| POST | `/videos/complete` | Confirm upload, trigger enqueue (202) |
| GET | `/videos?status=&q=&page=` | User list |
| GET | `/videos/:id` | Detail + result |
| DELETE | `/videos/:id` | Delete |
| POST | `/jobs/:id/retry` · `/jobs/:id/cancel` | Retry/cancel |
| GET | `/events` (SSE) | Live updates |
| GET/POST/PUT | `/job-positions` | Positions |
| GET | `/occupations?q=` | Occupation catalog search |
| POST/GET | `/batches` · `/batches/:id` | Batches |
| GET | `/batches/:id/candidates?sort=&filter=&page=` | Candidate table |
| PATCH | `/videos/:id/decision` · `/videos/:id/notes` | HR tag/notes |
| GET | `/videos/:id/fit?positionId=` | Fit vs position |
| POST | `/compare` | Compare data |
| POST | `/exports` · GET `/exports/:id` | Async export |
| GET/POST | `/org/members` | Team |
| DELETE | `/me/data` | Delete all personal data |

**Result payload (consumed)**
```json
{
  "videoId": "vid_01",
  "status": "completed",
  "modelVersion": "1.0",
  "modalitiesUsed": ["visual", "audio"],
  "ocean": { "openness": 0.58, "conscientiousness": 0.61, "extraversion": 0.54, "agreeableness": 0.63, "neuroticism": 0.47 },
  "likert": { "openness": 2, "conscientiousness": 3, "extraversion": 2, "agreeableness": 3, "neuroticism": 2 },
  "topOccupations": [{ "rank": 1, "name": "Managers", "similarity": 0.9987 }],
  "positionFit": { "positionId": "pos_1", "similarity": 0.97, "gaps": { "openness": -0.04 } },
  "qualityFlags": ["LOW_LIGHT"]
}
```

---

## 10. Technical Requirements

| Area | Requirement |
|---|---|
| Framework | React (Next.js or Vite SPA) + TypeScript (strict) |
| Styling | Tailwind CSS + component library |
| Server state | TanStack Query (caching, retries, invalidation from SSE events) |
| Client state | Lightweight store (Zustand) for upload tray and UI state |
| Forms | React Hook Form + Zod validation |
| Charts | Recharts or Chart.js (radar support), accessible fallbacks |
| Upload | Direct-to-storage via presigned URLs; Uppy/tus or custom chunking; Web Worker for hashing/thumbnail if needed |
| Tables | TanStack Table with virtualization |
| i18n | i18next / next-intl |
| PDF | Server-generated; frontend only triggers and downloads |
| Testing | Vitest/Jest + React Testing Library; Playwright E2E; axe for a11y |
| Quality gates | ESLint, Prettier, type-check, CI on PR |
| Browser support | Latest 2 versions of Chrome, Edge, Safari, Firefox |
| Performance | Initial JS < 250 KB gz for public pages; route-level code splitting; lazy-load charts |
| Security | No tokens in localStorage; CSP-friendly; sanitize notes; file type verified client + server; signed URLs not logged |
| Observability | Error tracking (e.g., Sentry), basic product analytics (no PII, no video content) |

---

## 11. States Checklist (every data screen must define)

- Loading (skeletons, not spinners, for lists/tables)
- Empty (with CTA)
- Error (retry button, error id)
- Partial (some items failed)
- Offline / reconnecting banner
- Permission denied (403) and not found (404)
- Session expired

---

## 12. Analytics Events (no PII)

`upload_started`, `upload_file_failed`, `upload_completed`, `result_viewed`, `pdf_downloaded`, `batch_created`, `batch_completed_viewed`, `candidate_viewed`, `decision_set`, `compare_opened`, `export_requested`, `language_changed`, `retry_clicked`.

---

## 13. Release Plan

| Phase | Scope | Exit criteria |
|---|---|---|
| **P1: Foundation** | Design system, app shell, auth, i18n, route guards | Login → role home works on all breakpoints |
| **P2: User flow** | Consent, multi-upload engine, upload tray, SSE status, My Videos, Result page | Upload 10 videos at once; statuses update live; results render |
| **P3: HR flow** | Positions, batch creation, batch detail table, candidate detail | HR submits a 50-video batch and reviews results as they arrive |
| **P4: Analysis and output** | Compare, history, export, notes/tags, team management | Export and compare verified end to end |
| **P5: Polish** | A11y audit, performance, error states, E2E suite, analytics | Lighthouse targets met; E2E green |

---

## 14. Acceptance Criteria (key)

1. Dropping 10 valid `.mp4` files shows 10 cards with thumbnails within 1 s; invalid files show reasons and do not block valid ones.
2. Submitting uploads all files in parallel (max concurrency respected); one forced failure leaves the other 9 unaffected and offers Retry for the failed one.
3. After navigating to another page during upload, the upload tray continues and shows accurate progress.
4. Each file moves Uploading → Queued → Processing (with stage) → Completed without a manual refresh.
5. Dropping the SSE connection triggers fallback/reconnect, and state is correct after resync.
6. A completed result shows OCEAN radar, five bars with Likert labels, Top-3 jobs, any quality warnings, and the disclaimer.
7. HR batch table updates live; sort order does not shift under the cursor mid-interaction.
8. HR can compare 2–5 candidates and export PDF/CSV with the disclaimer included.
9. Role isolation: a User cannot open `/hr/*`; HR cannot see another organization's batch (403/404 UI shown).
10. All core flows pass keyboard-only navigation and axe checks with zero critical violations.
11. Language switch ID ↔ EN updates all UI text, including status labels and errors, without reload.

---

## 15. Open Questions for Product/Backend

1. Exact upload limits (file size, files per action, min/max duration)? Is auto-trimming of longer videos done server-side?
2. Is raw video playback retained after processing (affects result header and retention UI)?
3. Does the API provide **queue position** and **ETA**? (If not, UI shows stage only.)
4. SSE vs WebSocket decision, and auth method for the event stream.
5. Likert labels and Top-N come from the API (preferred) or computed client-side?
6. Is the candidate self-upload link for HR (invite-by-link) in v1 or later?
7. Occupation catalog size and whether the frontend receives localized (Indonesian) occupation names.
8. PDF branding requirements (logo, org name on HR exports)?
9. Is there a billing/quota UI needed in v1?
