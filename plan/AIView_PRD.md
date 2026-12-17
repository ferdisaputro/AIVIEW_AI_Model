# AIView — Product Requirements Document (PRD)

| | |
|---|---|
| **Product** | AIView: Video-based Big Five Personality Prediction & Person-Job Fit Platform |
| **Version** | 1.0 (Draft) |
| **Date** | 17 December 2026 |
| **Status** | Draft for review |
| **Source** | Thesis proposal Chapters 2–3 (ChaLearn First Impressions V2, VGG-Face + VGGish → Bi-LSTM → Late Fusion) |

---

## 1. Overview

### 1.1 Problem Statement
Recruiters (HRD) spend significant time screening interview recordings, and candidates have little objective feedback on how they come across. AIView predicts apparent Big Five (OCEAN) personality traits from short interview videos using a multimodal deep learning model, then maps the result to the most suitable occupations (Person-Job Fit). Today the model exists as a research pipeline; there is no product that lets users and HR teams use it at scale.

### 1.2 Product Vision
A web application with two experiences on top of one AI engine:
- **Candidate / Individual User**: upload your own video(s), get a personality profile and Top-3 career recommendations for self-development.
- **HRD**: upload many candidate videos at once (bulk), track processing in real time, and compare candidates against job positions as a **decision-support tool**, never an automatic decision-maker.

### 1.3 Goals
1. Let both user types upload one or **multiple videos** in a single action.
2. Process videos **asynchronously through a queue and worker pool** so uploads never block and the GPU is never overloaded.
3. Return OCEAN scores (0–1), 3-level Likert labels, and Top-N Person-Job Fit recommendations.
4. Give HRD a candidate management and comparison workspace with exportable reports.
5. Be transparent about model limits (apparent personality, not psychological diagnosis).

### 1.4 Non-Goals (v1)
- No automated hire/reject decisions or candidate ranking that replaces human judgment.
- No clinical or psychological diagnosis.
- No live (real-time streaming) interview analysis.
- No text/transcript (NLP) modality; the model is visual + audio only.
- No native mobile apps (responsive web only).
- No ATS integrations (candidates for v2).

### 1.5 Success Metrics

| Category | Metric | Target (v1) |
|---|---|---|
| Model | MAE on ChaLearn test set (visual / audio / fused) | Fused ≤ best single modality (to be set after baseline) |
| Model | RMSE, R² | Reported per trait; fused ≥ single modality |
| Reliability | Job success rate (non-user-error) | ≥ 98% |
| Performance | Median time from upload to result, single video | ≤ 60 s (queue empty) |
| Performance | Batch of 50 videos completes | ≤ 30 min on single GPU worker |
| Usability | Upload-to-result flow completion rate | ≥ 85% |
| HR value | % of HR users who export or share a report | ≥ 40% |

---

## 2. Users and Personas

### 2.1 Candidate / Individual User ("User")
- **Who:** Job seeker, student, or professional who wants self-assessment.
- **Needs:** Easy upload, understandable results, career suggestions, privacy over their own data.
- **Pain points:** Doesn't know how they come across; generic career tests.

### 2.2 HRD / Recruiter ("HR")
- **Who:** HR staff screening many candidates for open positions.
- **Needs:** Bulk upload, progress visibility, side-by-side comparison, fit scoring against a target position, exportable reports.
- **Pain points:** Manually watching dozens of videos; inconsistent screening.

### 2.3 Admin (internal)
- Manages users/organizations, monitors queue and worker health, manages occupation profile data and model versions.

---

## 3. User Stories

### Candidate / User
| ID | Story | Priority |
|---|---|---|
| U-1 | As a user, I can register/login and manage my account. | P0 |
| U-2 | As a user, I can upload one or multiple `.mp4` videos at once. | P0 |
| U-3 | As a user, I can see the status of each upload (queued, processing, done, failed) without refreshing. | P0 |
| U-4 | As a user, I can view OCEAN scores with Low/Medium/High labels per video. | P0 |
| U-5 | As a user, I can see Top-3 recommended occupations with similarity scores. | P0 |
| U-6 | As a user, I can view my history and compare results across my videos. | P1 |
| U-7 | As a user, I can delete my videos and results permanently. | P0 |
| U-8 | As a user, I can download my result as PDF. | P1 |
| U-9 | As a user, I can retry a failed video. | P1 |

### HRD
| ID | Story | Priority |
|---|---|---|
| H-1 | As HR, I can create an organization workspace and invite HR team members. | P0 |
| H-2 | As HR, I can create a **Job Position** (pick from 263 occupation profiles or define a custom OCEAN target). | P0 |
| H-3 | As HR, I can create a **Batch** (e.g., "Frontend Dev – Dec 2026") and upload many candidate videos at once. | P0 |
| H-4 | As HR, I can attach candidate name/email/notes to each video. | P0 |
| H-5 | As HR, I can watch batch progress (X of N done, failures) in real time. | P0 |
| H-6 | As HR, I can view each candidate's OCEAN profile and fit score to a chosen job position. | P0 |
| H-7 | As HR, I can compare 2–5 candidates side by side. | P1 |
| H-8 | As HR, I can sort/filter candidates by fit score, trait, status, or date. | P1 |
| H-9 | As HR, I can export batch results to CSV/PDF. | P1 |
| H-10 | As HR, I can add private notes and a manual decision tag (Shortlisted / Rejected / On hold) set by a human. | P1 |
| H-11 | As HR, I can invite a candidate to upload their own video via a link (no account needed beyond consent). | P2 |

### Admin
| ID | Story | Priority |
|---|---|---|
| A-1 | As admin, I can see queue depth, worker status, failure rate, and avg processing time. | P1 |
| A-2 | As admin, I can retry/cancel stuck jobs and pause the queue. | P1 |
| A-3 | As admin, I can update occupation profile data and activate a new model version. | P2 |

---

## 4. Functional Requirements

### 4.1 Authentication and Roles
- Email + password login (and optional Google SSO); email verification.
- Roles: `USER`, `HR_MEMBER`, `HR_ADMIN`, `ADMIN`.
- HR accounts belong to an **Organization**; data is isolated per organization.
- Users can only see their own data; HR members only see their organization's batches.

### 4.2 Upload (Single and Multiple)
- Drag-and-drop and file picker accept **multiple files** in one action.
- **Validation (client + server):**
  - Format: `.mp4` (v1). Server validates the real container/codec, not just extension.
  - Max size per file: 100 MB (configurable). Max files per upload action: 20 for User, 100 for HR (configurable).
  - Must contain both a video and an audio track; otherwise flag as "audio missing" (see 4.5).
  - Recommended duration ~15 s (model trained on 15 s clips). Longer videos are handled per rule in 4.4.
- **Chunked/resumable upload** direct to object storage via pre-signed URLs (avoids tying up API servers).
- Per-file progress bar; one failed file does not cancel the others.
- **Consent checkbox required** before upload (see Section 8).
- Duplicate detection via file hash (warn, allow override).

### 4.3 Queue and Worker System
This is the core of the processing design.

**Flow**
1. After upload completes, the backend creates a `Video` record and a `Job` record (status `QUEUED`) and pushes a message to the queue.
2. The API returns immediately (HTTP 202) with job IDs.
3. Workers pull jobs, run the pipeline, write results, and update status.
4. The frontend receives status updates via **Server-Sent Events/WebSocket** (fallback: polling every 3 s).

**Job states**

```
QUEUED → PREPROCESSING → PREDICTING → FUSING → RECOMMENDING → COMPLETED
   │            │              │          │           │
   └────────────┴──────────────┴──────────┴───────────┴──→ FAILED (retryable) ──→ DEAD (after max retries)
QUEUED / PROCESSING → CANCELLED (user/admin action)
```

**Requirements**
- **Async & durable:** Jobs survive API/worker restarts (persistent broker + DB as source of truth).
- **Worker types** (separate queues so GPU is not wasted on CPU work):
  - `preprocess` queue (CPU workers): audio demux, frame extraction, face detection, resize.
  - `inference` queue (GPU worker): VGG-Face, VGGish, Bi-LSTM visual/audio predictions.
  - `postprocess` queue (CPU): late fusion, T-score conversion, cosine similarity, DB write.
- **Parallelism inside a job:** visual and audio preprocessing/prediction run in parallel; fusion runs after both complete (matches thesis pipeline).
- **Concurrency limits:** GPU worker concurrency is configurable (default 1–2 jobs for a 6 GB VRAM card). Models are loaded once per worker process, not per job.
- **Fairness:** One large HR batch must not starve single-video users. Use per-organization/user concurrency caps and a priority scheme (single uploads = higher priority than bulk items).
- **Retries:** Up to 3 retries with exponential backoff for transient errors (OOM, timeout, I/O). Non-retryable errors (no face detected, corrupt file) go straight to `FAILED` with a clear reason.
- **Idempotency:** Re-running a job for the same video + model version overwrites rather than duplicates results.
- **Timeouts:** Per-stage timeout (default 5 min per job); stuck jobs are re-queued by a watchdog.
- **Dead-letter queue:** Jobs that exhaust retries are parked and visible to Admin.
- **Cancellation:** Queued jobs can be cancelled; in-flight jobs are cancelled at the next stage boundary.
- **Batch aggregation:** A Batch's status is derived from its jobs (`PENDING`, `RUNNING`, `PARTIAL`, `COMPLETED`, `FAILED`). A batch is usable as soon as some results exist.
- **Observability:** Metrics for queue depth, wait time, processing time per stage, failure reasons, GPU utilization.

### 4.4 AI Pipeline (per video)
Based on the thesis methodology; the PRD requires the engine to expose this as a versioned service.

**Visual stream**
1. Uniform-sample **30 frames** across the video.
2. Face detection with OpenCV; crop and resize to **224×224**.
3. VGG-Face **FC7** embeddings → tensor **30 × 4096**.
4. Visual Bi-LSTM → 5 OCEAN scores (0–1).

**Audio stream**
1. Demux audio; segment into **0.96 s** windows.
2. Log-mel spectrogram → VGGish → embeddings (**N × 128**, thesis uses 15 × 128).
3. Audio Bi-LSTM → 5 OCEAN scores (0–1).

**Late fusion:** Average visual and audio predictions per trait (thesis: simple averaging at the final stage).

**Handling edge cases**
| Case | Behavior |
|---|---|
| Video longer than ~15 s | Use the first 15 s by default, or center clip (configurable); show a notice. v2: sliding windows + aggregation. |
| Video shorter than 15 s | Pad/repeat or reject below a minimum (e.g., < 5 s) with a clear message. |
| No face detected in some frames | Skip those frames; if < threshold (e.g., < 50% of frames), fail with "face not detected". |
| Multiple faces | Use the largest/most central face; warn in result. |
| No audio track / silent | Run **visual-only** prediction and mark result as "visual only (audio unavailable)". |
| Poor quality (dark, blurry) | Run, but attach a **quality warning** flag. |

### 4.5 Post-processing: Likert and Person-Job Fit
- **OCEAN scores:** continuous 0–1 per trait.
- **Likert categorization:** Low (1), Medium (2), High (3). Thresholds must be defined and documented (see Open Questions; e.g., terciles of the training distribution).
- **T-score conversion:**
  - `Z = (X − μ) / σ`, `T = 10·Z + 50`
  - μ and σ come from a documented reference distribution (see Open Questions).
- **Person-Job Fit:**
  - Candidate vector `P = [N, E, O, A, C]` (T-scores) vs. each occupation vector `J` from the *Personality Profiles of 263 Occupations* dataset.
  - **Cosine similarity**; return **Top-3** occupations with scores (N configurable).
  - HR can also compute fit against **one specific Job Position** (single score + trait-by-trait gap view).
- Show a plain-language explanation for each trait and recommendation.

### 4.6 User Dashboard (Candidate)
- **Upload page:** multi-file dropzone, consent, per-file status.
- **My Videos:** list with status chips (Queued / Processing / Done / Failed), timestamps, retry/delete.
- **Result page (per video):**
  - OCEAN radar chart and bar chart (0–1 values)
  - Likert label per trait with short interpretation
  - Top-3 occupation recommendations with similarity score
  - Quality/limitations notice (apparent personality, short clip, etc.)
  - Download PDF
- **History/compare:** trend across multiple videos.

### 4.7 HRD Dashboard
- **Organization workspace:** members, roles, billing/usage (future).
- **Job Positions:** list/create/edit; choose from occupation catalog or custom OCEAN target.
- **Batches:**
  - Create batch → pick Job Position (optional) → multi-upload → per-candidate metadata (name, email, notes).
  - Live progress bar and per-item status table; failed items show reason and "retry".
- **Candidate table (per batch):** name, status, five OCEAN values, fit score to selected position, Top-3 occupations, quality flags, HR decision tag. Sortable and filterable.
- **Candidate detail:** same as User result page plus HR notes and decision tag.
- **Compare view:** 2–5 candidates, radar overlay, trait table, fit scores.
- **Export:** CSV (table) and PDF (candidate/batch report).
- **Audit log:** who viewed/exported/decided what.
- **Persistent disclaimer:** "Decision-support only. Not a psychological diagnosis. Final decisions must be made by humans."

### 4.8 Admin Console
- Queue/worker dashboard, job search, retry/cancel/pause.
- User/organization management.
- Model version registry and activation; occupation dataset management.
- System health and error reports.

### 4.9 Notifications
- In-app toast and notification center when a video or batch completes or fails.
- Optional email: "Your batch is ready" (HR) and "Your results are ready" (User).

---

## 5. System Architecture

### 5.1 Components
```
┌────────────┐   HTTPS   ┌──────────────┐        ┌───────────────┐
│  Frontend  │──────────▶│  Backend API │───────▶│  PostgreSQL   │
│ (Web SPA)  │◀──SSE/WS──│  (REST+SSE)  │        └───────────────┘
└─────┬──────┘           └──────┬───────┘
      │ pre-signed upload       │ enqueue
      ▼                         ▼
┌──────────────┐          ┌───────────────┐   consume   ┌────────────────────────┐
│ Object Store │◀─────────│ Queue/Broker  │────────────▶│ Workers                │
│ (videos,     │  read/   │ (Redis/RabbitMQ)           │  • preprocess (CPU)    │
│  features)   │  write   └───────────────┘             │  • inference (GPU)     │
└──────────────┘                                        │  • postprocess (CPU)   │
                                                        └────────────────────────┘
```

### 5.2 Suggested Tech Stack (aligned with the thesis environment)
| Layer | Suggestion | Notes |
|---|---|---|
| Frontend | React/Next.js + Tailwind, charting (Recharts/Chart.js) | Responsive, SSE client |
| Backend API | FastAPI (Python) | Same language as the AI engine; async-friendly |
| Queue | Redis + Celery (or RQ/Dramatiq); RabbitMQ if stronger delivery guarantees are needed | Separate queues per stage |
| Workers | Python; TensorFlow/Keras (Bi-LSTM), PyTorch + TorchVGGish, OpenCV | GPU worker with CUDA/cuDNN |
| Database | PostgreSQL | Source of truth for job state |
| Storage | S3-compatible (MinIO for self-hosted) | Videos, extracted features (`.npy`), PDFs |
| Realtime | SSE (or WebSocket) | Pub/Sub from Redis |
| Deployment | Docker Compose (v1), Kubernetes later | WSL2/NVIDIA container toolkit for dev |

### 5.3 Data Model (core entities)
- **User**(id, email, role, org_id, created_at)
- **Organization**(id, name)
- **JobPosition**(id, org_id, name, source `occupation|custom`, target_oceans, created_by)
- **Batch**(id, org_id/user_id, job_position_id?, name, status, created_at)
- **Video**(id, batch_id?, owner_id, candidate_name?, candidate_email?, storage_key, sha256, duration, size, consent_at, deleted_at)
- **Job**(id, video_id, status, stage, attempts, error_code, error_message, queued_at, started_at, finished_at, worker_id, model_version)
- **Prediction**(id, video_id, job_id, visual_ocean[5], audio_ocean[5], fused_ocean[5], likert[5], t_scores[5], quality_flags, modalities_used, model_version)
- **Recommendation**(id, prediction_id, occupation_id, rank, similarity)
- **PositionFit**(id, prediction_id, job_position_id, similarity, trait_gaps)
- **Occupation**(id, isco_name, n, e, o, a, c)
- **HRDecision**(id, video_id, decided_by, tag, note, created_at)
- **AuditLog**(id, actor_id, action, entity, entity_id, ts)

### 5.4 API Outline
| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/auth/register`, `/auth/login` | Auth |
| POST | `/uploads/presign` | Get pre-signed URLs for multiple files |
| POST | `/videos/complete` | Confirm uploads, create Video + Job, enqueue (returns 202 + job IDs) |
| GET | `/videos` / `/videos/{id}` | List / detail incl. status & result |
| DELETE | `/videos/{id}` | Delete video and derived data |
| POST | `/jobs/{id}/retry` · `/jobs/{id}/cancel` | Retry / cancel |
| GET | `/events` (SSE) | Live job/batch status stream |
| POST | `/batches` · GET `/batches/{id}` | Create / view batch (HR) |
| GET | `/batches/{id}/candidates?sort=&filter=` | Candidate table |
| POST/GET | `/job-positions` | Manage job positions |
| GET | `/videos/{id}/fit?position_id=` | Fit vs. a position |
| POST | `/compare` | Compare candidates |
| GET | `/batches/{id}/export?format=csv\|pdf` | Export |
| GET | `/admin/queue`, `/admin/jobs` | Admin monitoring |

---

## 6. Non-Functional Requirements

| Area | Requirement |
|---|---|
| **Performance** | API p95 < 300 ms for non-upload endpoints. Single 15 s video processed in ≤ 60 s on RTX 4050 6 GB with empty queue (to be validated). |
| **Scalability** | Horizontal scaling of CPU workers; GPU workers scale by adding nodes. Queue depth–based autoscaling in later phases. |
| **Resource limits** | Respect 6 GB VRAM: batch size and worker concurrency tuned to avoid OOM; models loaded once and kept warm. |
| **Reliability** | No job loss on restart; at-least-once delivery with idempotent processing. |
| **Security** | TLS everywhere, encrypted storage at rest, signed URLs with short expiry, RBAC, per-org isolation, rate limiting, virus/format validation on uploads. |
| **Privacy** | Face/voice data is sensitive biometric data. Minimize retention; configurable auto-delete (default: raw video deleted after processing or N days). See Section 8. |
| **Accessibility** | WCAG 2.1 AA for core flows. |
| **Localization** | UI in Indonesian and English. |
| **Browser support** | Latest Chrome, Edge, Safari, Firefox; mobile web. |
| **Maintainability** | Versioned models and APIs; reproducible Docker builds; CI for tests. |

---

## 7. Key UX Flows

### 7.1 Candidate: Multi-Upload
1. Login → **Upload** → drop 1–N videos.
2. Accept consent → Submit.
3. Files upload in parallel with progress; each becomes a card (`Queued`).
4. Cards update live: `Processing` → `Done` (or `Failed` + reason + Retry).
5. Click a card → result page.

### 7.2 HRD: Batch Screening
1. **Create Position** (e.g., "Marketing Manager" → pick from occupation list or set custom target).
2. **New Batch** → select position → drop up to 100 videos → enter candidate names (inline table or CSV mapping).
3. Submit → batch page shows overall progress ("37/60 done, 2 failed").
4. Results appear incrementally in the candidate table; HR sorts by fit.
5. Open candidate → review profile → add note/tag.
6. Compare shortlisted candidates → Export PDF/CSV.

---

## 8. Ethics, Privacy, and Compliance

This product processes biometric-adjacent data (face, voice) and influences hiring, a high-risk context. Requirements:

1. **Apparent personality disclaimer.** The model predicts *first-impression/apparent* traits learned from crowd annotations, not validated clinical personality. Show this on every result and export.
2. **Human in the loop.** The system never auto-rejects or auto-ranks candidates into decisions. Fit scores are informational. HR decision tags are manual.
3. **Informed consent.** Explicit, recorded consent before upload (what is processed, purpose, retention, who sees it). For HR-invited candidates, consent is captured on the candidate's own link.
4. **Data protection.** Align with Indonesia's Personal Data Protection Law (UU PDP No. 27/2022) and GDPR principles: purpose limitation, data minimization, right to access and deletion, breach procedures. Legal review required before launch.
5. **Retention.** Default delete raw videos after feature extraction (keep features + results only), configurable per organization. Hard-delete on user request within a defined SLA.
6. **Bias monitoring.** The ChaLearn dataset has known demographic and annotation biases. Evaluate performance across gender/ethnicity/age subsets where labels are available; document findings; do not market as bias-free.
7. **Transparency.** Provide a "How this works / limitations" page and a model card (training data, metrics, known weaknesses).
8. **Access control and audit.** All HR views, exports, and decisions are logged.

---

## 9. Release Plan

| Phase | Scope | Exit Criteria |
|---|---|---|
| **M0: Engine packaging** (2–3 wks) | Package visual/audio/fusion/PJ-Fit as a callable service with a versioned model registry; define input/output contract. | Single video → JSON result reproduces notebook metrics. |
| **M1: Core platform** (4 wks) | Auth, single + multi upload, object storage, queue + workers, job states, live status, result page. | 20 concurrent uploads processed with no job loss. |
| **M2: HRD workspace** (4 wks) | Organizations, job positions, batches, candidate table, compare, notes/tags, export. | HR completes a 50-video batch end to end. |
| **M3: Hardening** (3 wks) | Retries/DLQ, fairness caps, admin console, observability, security review, consent/retention features. | Load test passed; security checklist done. |
| **M4: Beta** (2 wks) | Pilot with real HR users and candidates; collect feedback. | Success metrics baseline established. |

*Thesis timeline note: the research plan covers Mar 2026 to Feb 2027, so the platform build overlaps with the Deployment phase of CRISP-DM. The plan above is the detailed breakdown of that phase.*

---

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Limited GPU (RTX 4050, 6 GB) bottlenecks large batches | Long waits | Dedicated inference queue, concurrency = 1–2, warm models, FP16 inference, optional cloud GPU worker |
| Model trained on 15 s English-language vlogs; real interviews differ | Lower real-world accuracy | Quality warnings, clip handling rules, pilot validation, calibration study |
| Algorithmic bias in hiring context | Legal/ethical harm | Human-in-loop, bias evaluation, disclaimers, legal review |
| Biometric data breach | Severe | Encryption, minimal retention, strict RBAC, audit logs |
| One HR batch starves everyone else | Poor UX | Per-tenant concurrency caps, priority queues |
| Silent/no-face/poor-quality uploads | Failed or misleading results | Validation, quality flags, visual-only fallback, clear errors |
| Users over-trust scores | Misuse | Prominent disclaimers, plain-language explanations, no single "good/bad" verdict |

---

## 11. Open Questions (need decisions before build)

These come from gaps/inconsistencies in the current thesis document and product scope:

1. **Z-score reference (μ, σ):** Equation (1) needs population mean/SD for the model's 0–1 outputs. Use the ChaLearn training-set distribution? Must be fixed and documented.
2. **Likert thresholds:** What cut-offs define Low/Medium/High (terciles, fixed 0.33/0.66, or standard-deviation based)?
3. **Occupation data scope:** Table 1 shows 7 rows, while the text says 263 occupations. Confirm the full dataset and its license for commercial/product use.
4. **Evaluation metrics:** Section 3.3.5 mentions "MSE" and "PCC" in the comparison sentence, but only MAE, RMSE, and R² are defined. Align the metric set (add PCC or remove).
5. **Audio shape:** 15 × 128 implies ~14.4 s of 0.96 s segments for a 15 s video. Confirm padding/truncation behavior.
6. **Long videos:** Real interviews are minutes long. Is v1 limited to 15 s clips (e.g., auto-trim), or do we need sliding-window aggregation in v1?
7. **Candidate self-service for HR:** Is the candidate invite link (H-11) in scope for v1?
8. **Hosting:** Self-hosted GPU (lab machine) vs. cloud GPU? This drives the worker deployment and cost model.
9. **Monetization/tenancy:** Free pilot vs. paid plans, and per-org quotas.
10. **Retention policy default:** Delete raw video immediately after processing, or keep N days for HR review?

---

## 12. Appendix

### A. Glossary
- **OCEAN / Big Five:** Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism.
- **Apparent personality:** Personality as perceived by observers from short behavior samples (first impressions).
- **Late Fusion:** Combining predictions of separately processed modalities at the end.
- **Person-Job Fit (P-J Fit):** Similarity between a person's personality profile and an occupation's typical profile.
- **T-score:** Standardized score with mean 50 and SD 10.
- **DLQ:** Dead-letter queue for jobs that repeatedly fail.

### B. Sample Result Payload
```json
{
  "video_id": "vid_01H...",
  "status": "COMPLETED",
  "model_version": "aiview-bilstm-latefusion-1.0",
  "modalities_used": ["visual", "audio"],
  "ocean": {
    "openness": 0.58,
    "conscientiousness": 0.61,
    "extraversion": 0.54,
    "agreeableness": 0.63,
    "neuroticism": 0.47
  },
  "likert": {
    "openness": 2, "conscientiousness": 3, "extraversion": 2,
    "agreeableness": 3, "neuroticism": 2
  },
  "top_occupations": [
    {"rank": 1, "name": "Managers", "similarity": 0.9987},
    {"rank": 2, "name": "Unspecified Team Leaders", "similarity": 0.9983},
    {"rank": 3, "name": "Unspecified Heads of Department", "similarity": 0.9979}
  ],
  "quality_flags": [],
  "disclaimer": "Apparent personality estimate for decision support only."
}
```
*(Values are illustrative.)*

### C. Acceptance Criteria Highlights
- Uploading 10 videos in one action creates 10 jobs; the UI shows 10 independent statuses and one failure does not affect others.
- Killing a worker mid-job results in the job being re-queued and completed without duplicate results.
- An HR batch of 100 videos does not delay a single-video user's job by more than 2× its normal time.
- A video with no detectable face fails with a clear, actionable message and can be retried after re-upload.
- Deleting a video removes the raw file, features, predictions, and recommendations, and the action is logged.
