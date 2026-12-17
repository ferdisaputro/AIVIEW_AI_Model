CREATE TABLE `users` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `username` varchar(50) UNIQUE NOT NULL,
  `password_hash` varchar(255) NOT NULL,
  `full_name` varchar(200),
  `role` ENUM ('candidate', 'hr') NOT NULL DEFAULT 'candidate',
  `created_at` timestamp NOT NULL DEFAULT (now())
);

CREATE TABLE `occupations` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `name` varchar(255) NOT NULL,
  `neuroticism` decimal(5,2) NOT NULL,
  `extraversion` decimal(5,2) NOT NULL,
  `openness` decimal(5,2) NOT NULL,
  `agreeableness` decimal(5,2) NOT NULL,
  `conscientiousness` decimal(5,2) NOT NULL
);

CREATE TABLE `job_positions` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `owner_id` integer NOT NULL,
  `name` varchar(200) NOT NULL,
  `description` text,
  `source` ENUM ('catalog', 'custom') NOT NULL,
  `occupation_id` integer COMMENT 'Used when source = catalog',
  `target_neuroticism` decimal(5,2),
  `target_extraversion` decimal(5,2),
  `target_openness` decimal(5,2),
  `target_agreeableness` decimal(5,2),
  `target_conscientiousness` decimal(5,2),
  `created_at` timestamp NOT NULL DEFAULT (now())
);

CREATE TABLE `batches` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `owner_id` integer NOT NULL,
  `position_id` integer COMMENT 'Optional target position',
  `name` varchar(200) NOT NULL,
  `created_at` timestamp NOT NULL DEFAULT (now())
);

CREATE TABLE `videos` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `owner_id` integer NOT NULL,
  `batch_id` integer COMMENT 'NULL for candidate self-uploads',
  `filename` varchar(255) NOT NULL,
  `file_path` varchar(500) NOT NULL,
  `duration_seconds` decimal(6,2),
  `candidate_name` varchar(200),
  `candidate_email` varchar(255),
  `decision` ENUM ('none', 'shortlisted', 'on_hold', 'rejected') NOT NULL DEFAULT 'none',
  `notes` text,
  `created_at` timestamp NOT NULL DEFAULT (now())
);

CREATE TABLE `jobs` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `video_id` integer UNIQUE NOT NULL COMMENT 'One queue row per video; retries reuse the same row',
  `status` ENUM ('queued', 'processing', 'completed', 'failed', 'dead', 'cancelled') NOT NULL DEFAULT 'queued',
  `stage` ENUM ('preprocessing', 'predicting', 'fusing', 'recommending'),
  `retry_count` smallint NOT NULL DEFAULT 0 COMMENT 'Number of retries used so far',
  `max_retries` smallint NOT NULL DEFAULT 3 COMMENT 'Retry limit. When retry_count >= max_retries, set status = dead',
  `next_retry_at` timestamp COMMENT 'Worker skips queued jobs until this time (backoff)',
  `error_code` varchar(50) COMMENT 'e.g. NO_FACE_DETECTED, VIDEO_CORRUPT, WORKER_ERROR',
  `error_message` text,
  `locked_by` varchar(100) COMMENT 'Worker id that claimed the job',
  `locked_at` timestamp,
  `enqueued_at` timestamp NOT NULL DEFAULT (now()),
  `started_at` timestamp,
  `finished_at` timestamp,
  `updated_at` timestamp NOT NULL DEFAULT (now())
);

CREATE TABLE `results` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `video_id` integer UNIQUE NOT NULL,
  `model_version` varchar(20) NOT NULL,
  `used_audio` boolean NOT NULL DEFAULT true COMMENT 'false => visual-only result',
  `openness` decimal(5,4) NOT NULL,
  `conscientiousness` decimal(5,4) NOT NULL,
  `extraversion` decimal(5,4) NOT NULL,
  `agreeableness` decimal(5,4) NOT NULL,
  `neuroticism` decimal(5,4) NOT NULL,
  `quality_flags` varchar(255) COMMENT 'Comma-separated, e.g. LOW_LIGHT,MULTIPLE_FACES',
  `created_at` timestamp NOT NULL DEFAULT (now())
);

CREATE TABLE `result_occupations` (
  `id` integer PRIMARY KEY AUTO_INCREMENT,
  `result_id` integer NOT NULL,
  `occupation_id` integer NOT NULL,
  `rank` smallint NOT NULL,
  `similarity` decimal(6,5) NOT NULL COMMENT 'Cosine similarity 0-1'
);

CREATE INDEX `videos_index_0` ON `videos` (`owner_id`);

CREATE INDEX `videos_index_1` ON `videos` (`batch_id`);

CREATE INDEX `jobs_index_2` ON `jobs` (`status`, `next_retry_at`, `enqueued_at`);

CREATE UNIQUE INDEX `result_occupations_index_3` ON `result_occupations` (`result_id`, `rank`);

ALTER TABLE `batches` COMMENT = 'Progress counts (done/failed/queued) are computed from jobs.status (via videos), not stored.';

ALTER TABLE `videos` COMMENT = 'Processing status lives in jobs (1 job per video).';

ALTER TABLE `jobs` COMMENT = 'Retry flow: on error -> if retry_count < max_retries: retry_count += 1,
status = queued, next_retry_at = now() + backoff. Otherwise status = dead.
Non-retryable errors (e.g. NO_FACE_DETECTED) can go straight to dead.
';

ALTER TABLE `job_positions` ADD FOREIGN KEY (`owner_id`) REFERENCES `users` (`id`);

ALTER TABLE `job_positions` ADD FOREIGN KEY (`occupation_id`) REFERENCES `occupations` (`id`);

ALTER TABLE `batches` ADD FOREIGN KEY (`owner_id`) REFERENCES `users` (`id`);

ALTER TABLE `batches` ADD FOREIGN KEY (`position_id`) REFERENCES `job_positions` (`id`);

ALTER TABLE `videos` ADD FOREIGN KEY (`owner_id`) REFERENCES `users` (`id`);

ALTER TABLE `videos` ADD FOREIGN KEY (`batch_id`) REFERENCES `batches` (`id`);

ALTER TABLE `jobs` ADD FOREIGN KEY (`video_id`) REFERENCES `videos` (`id`);

ALTER TABLE `results` ADD FOREIGN KEY (`video_id`) REFERENCES `videos` (`id`);

ALTER TABLE `result_occupations` ADD FOREIGN KEY (`result_id`) REFERENCES `results` (`id`);

ALTER TABLE `result_occupations` ADD FOREIGN KEY (`occupation_id`) REFERENCES `occupations` (`id`);
