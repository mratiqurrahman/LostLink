-- LostLink Claim Workflow: run after the base schema and encrypted-secret migration.
CREATE TABLE IF NOT EXISTS claims (
  id CHAR(36) PRIMARY KEY,
  lost_post_id CHAR(36) NOT NULL,
  found_post_id CHAR(36) NOT NULL,
  claimant_user_id CHAR(36) NOT NULL,
  finder_user_id CHAR(36) NOT NULL,
  status VARCHAR(32) NOT NULL DEFAULT 'VERIFICATION_PENDING',
  total_secret_details INT NOT NULL,
  required_correct INT NOT NULL,
  correct_answers INT NULL,
  verification_attempts INT NOT NULL DEFAULT 0,
  verified_at DATETIME NULL,
  decision_note VARCHAR(500) NULL,
  decided_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_claim_lost FOREIGN KEY(lost_post_id) REFERENCES posts(id) ON DELETE CASCADE,
  CONSTRAINT fk_claim_found FOREIGN KEY(found_post_id) REFERENCES posts(id) ON DELETE CASCADE,
  CONSTRAINT fk_claim_claimant FOREIGN KEY(claimant_user_id) REFERENCES users(id),
  CONSTRAINT fk_claim_finder FOREIGN KEY(finder_user_id) REFERENCES users(id),
  UNIQUE KEY uq_claim_pair(lost_post_id,found_post_id,claimant_user_id),
  INDEX idx_claimant_status(claimant_user_id,status,created_at),
  INDEX idx_finder_status(finder_user_id,status,created_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS claim_questions (
  id CHAR(36) PRIMARY KEY,
  claim_id CHAR(36) NOT NULL,
  question_text VARCHAR(500) NOT NULL,
  sort_order INT NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_claim_question_claim FOREIGN KEY(claim_id) REFERENCES claims(id) ON DELETE CASCADE,
  INDEX idx_claim_question_order(claim_id,sort_order)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS claim_question_answers (
  id CHAR(36) PRIMARY KEY,
  question_id CHAR(36) NOT NULL,
  claimant_user_id CHAR(36) NOT NULL,
  answer_encrypted TEXT NOT NULL,
  answered_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_claim_answer_question FOREIGN KEY(question_id) REFERENCES claim_questions(id) ON DELETE CASCADE,
  CONSTRAINT fk_claim_answer_user FOREIGN KEY(claimant_user_id) REFERENCES users(id),
  UNIQUE KEY uq_claim_question_answer(question_id),
  INDEX idx_claim_answer_user(claimant_user_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS claim_status_history (
  id CHAR(36) PRIMARY KEY,
  claim_id CHAR(36) NOT NULL,
  status VARCHAR(32) NOT NULL,
  actor_user_id CHAR(36) NULL,
  note VARCHAR(500) NULL,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  CONSTRAINT fk_claim_history_claim FOREIGN KEY(claim_id) REFERENCES claims(id) ON DELETE CASCADE,
  CONSTRAINT fk_claim_history_actor FOREIGN KEY(actor_user_id) REFERENCES users(id),
  INDEX idx_claim_history(claim_id,created_at)
) ENGINE=InnoDB;
