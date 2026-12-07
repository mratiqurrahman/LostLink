CREATE DATABASE IF NOT EXISTS lostlink_new CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE lostlink_new;

CREATE TABLE IF NOT EXISTS users (
  id CHAR(36) PRIMARY KEY,
  full_name VARCHAR(120) NOT NULL,
  email VARCHAR(190) NOT NULL UNIQUE,
  phone VARCHAR(32) NULL,
  password_hash VARCHAR(255) NOT NULL,
  account_role ENUM('USER','ADMIN','MODERATOR') NOT NULL DEFAULT 'USER',
  account_status ENUM('ACTIVE','SUSPENDED') NOT NULL DEFAULT 'ACTIVE',
  suspended_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  INDEX idx_user_status(account_status)
) ENGINE=InnoDB;

ALTER TABLE users MODIFY account_role ENUM('USER','ADMIN','MODERATOR') NOT NULL DEFAULT 'USER';

CREATE TABLE IF NOT EXISTS categories (
  id BIGINT PRIMARY KEY,
  name VARCHAR(100) NOT NULL UNIQUE,
  sort_order INT NOT NULL
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS subcategories (
  id BIGINT PRIMARY KEY,
  category_id BIGINT NOT NULL,
  name VARCHAR(100) NOT NULL,
  sort_order INT NOT NULL,
  is_other BOOLEAN NOT NULL DEFAULT FALSE,
  UNIQUE KEY uq_subcategory(category_id,name),
  CONSTRAINT fk_sub_category FOREIGN KEY(category_id) REFERENCES categories(id)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS secret_detail_templates (
  template_id VARCHAR(16) PRIMARY KEY,
  subcategory_id BIGINT NOT NULL,
  field_name VARCHAR(100) NOT NULL,
  prompt VARCHAR(255) NOT NULL,
  input_type VARCHAR(60) NOT NULL,
  answer_rule VARCHAR(500) NOT NULL,
  matching_rule VARCHAR(80) NOT NULL,
  safety_note VARCHAR(700) NOT NULL,
  active BOOLEAN NOT NULL DEFAULT TRUE,
  CONSTRAINT fk_template_subcategory FOREIGN KEY(subcategory_id) REFERENCES subcategories(id),
  INDEX idx_template_subcategory(subcategory_id,active)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS posts (
  id CHAR(36) PRIMARY KEY,
  user_id CHAR(36) NOT NULL,
  post_type ENUM('LOST','FOUND') NOT NULL,
  category_id BIGINT NOT NULL,
  subcategory_id BIGINT NOT NULL,
  other_item_name VARCHAR(100) NULL,
  short_description VARCHAR(60) NOT NULL,
  event_at DATETIME NOT NULL,
  latitude DECIMAL(10,7) NULL,
  longitude DECIMAL(10,7) NULL,
  contact_type ENUM('EMAIL','PHONE') NULL,
  contact_value_encrypted TEXT NULL,
  post_status ENUM('ACTIVE','MATCHED','CLOSED','REMOVED') NOT NULL DEFAULT 'ACTIVE',
  matching_status ENUM('PENDING','READY','FAILED') NOT NULL DEFAULT 'PENDING',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_post_user FOREIGN KEY(user_id) REFERENCES users(id),
  CONSTRAINT fk_post_category FOREIGN KEY(category_id) REFERENCES categories(id),
  CONSTRAINT fk_post_subcategory FOREIGN KEY(subcategory_id) REFERENCES subcategories(id),
  INDEX idx_post_match(post_type,post_status,category_id,subcategory_id),
  INDEX idx_post_user(user_id,created_at),
  INDEX idx_post_event(event_at)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS post_photos (
  id CHAR(36) PRIMARY KEY,
  post_id CHAR(36) NOT NULL,
  storage_key VARCHAR(500) NOT NULL,
  content_type VARCHAR(80) NOT NULL,
  byte_size BIGINT NOT NULL,
  sort_order INT NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_photo_post FOREIGN KEY(post_id) REFERENCES posts(id) ON DELETE CASCADE,
  INDEX idx_photo_post(post_id,sort_order)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS post_secret_details (
  id CHAR(36) PRIMARY KEY,
  post_id CHAR(36) NOT NULL,
  template_id VARCHAR(16) NOT NULL,
  answer_digest CHAR(64) NOT NULL,
  answer_encrypted TEXT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_secret_post FOREIGN KEY(post_id) REFERENCES posts(id) ON DELETE CASCADE,
  CONSTRAINT fk_secret_template FOREIGN KEY(template_id) REFERENCES secret_detail_templates(template_id),
  UNIQUE KEY uq_post_template(post_id,template_id)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS match_candidates (
  id CHAR(36) PRIMARY KEY,
  lost_post_id CHAR(36) NOT NULL,
  found_post_id CHAR(36) NOT NULL,
  candidate_rank INT NOT NULL,
  raw_logit DOUBLE NOT NULL,
  calibrated_probability DOUBLE NOT NULL,
  scored_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_match_pair(lost_post_id,found_post_id),
  CONSTRAINT fk_match_lost FOREIGN KEY(lost_post_id) REFERENCES posts(id) ON DELETE CASCADE,
  CONSTRAINT fk_match_found FOREIGN KEY(found_post_id) REFERENCES posts(id) ON DELETE CASCADE,
  INDEX idx_match_lost(lost_post_id,candidate_rank)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS user_notifications (
  id CHAR(36) PRIMARY KEY,
  user_id CHAR(36) NOT NULL,
  title VARCHAR(140) NOT NULL,
  body VARCHAR(500) NOT NULL,
  notification_type VARCHAR(50) NOT NULL,
  read_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_notification_user FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
  INDEX idx_notification_user(user_id,created_at)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS audit_events (
  id CHAR(36) PRIMARY KEY,
  actor_user_id CHAR(36) NULL,
  event_type VARCHAR(80) NOT NULL,
  entity_type VARCHAR(80) NOT NULL,
  entity_id CHAR(36) NULL,
  event_metadata JSON NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_audit_actor FOREIGN KEY(actor_user_id) REFERENCES users(id),
  INDEX idx_audit_created(created_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS auth_login_attempts (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  email VARCHAR(190) NOT NULL,
  ip_address VARCHAR(45) NOT NULL,
  attempted_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  succeeded BOOLEAN NOT NULL DEFAULT FALSE,
  INDEX idx_login_email_time(email,ip_address,attempted_at)
) ENGINE=InnoDB;

