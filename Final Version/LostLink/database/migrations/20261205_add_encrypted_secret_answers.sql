-- Keep the irreversible HMAC digest for validation and add a reversible encrypted copy for Owner/Admin display.
-- Safe to run on databases where the column already exists (MariaDB 10.0.2+).
ALTER TABLE post_secret_details
  ADD COLUMN IF NOT EXISTS answer_encrypted TEXT NULL AFTER answer_digest;
