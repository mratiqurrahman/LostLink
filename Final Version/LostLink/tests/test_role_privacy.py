from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
controller = (ROOT / "backend/src/main/java/com/lostlink/controller/LostLinkApiController.java").read_text(encoding="utf-8")
app = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
schema = (ROOT / "database/schema.sql").read_text(encoding="utf-8")
migration = (ROOT / "database/migrations/20261205_add_encrypted_secret_answers.sql").read_text(encoding="utf-8")

assert "answer_digest,answer_encrypted" in controller
assert "security.secretDigest(answer),security.encrypt(answer)" in controller
assert "answer_encrypted TEXT NULL" in schema
assert "ADD COLUMN IF NOT EXISTS answer_encrypted" in migration
assert '@GetMapping("/admin/posts/{postId}")' in controller
assert "requireAdmin(account)" in controller
assert 'if(!accountId.equals(String.valueOf(post.get("user_id")))&&!admin(account))' in controller
assert '!id.equals(String.valueOf(row.get("user_id")))&&!admin(account)' in controller
assert "if(!admin(account)) requireMember(account);" in controller
assert 'if(!admin(u)) return Map.of("moderatorAccess",true);' in controller
assert "p.short_description AS description,DATE_FORMAT(p.event_at,'%Y-%m-%d') AS date" in controller
staff_start = controller.index("if(!admin(u)) {", controller.index('@GetMapping("/staff/posts")'))
staff_end = controller.index('@PostMapping("/staff/posts/{postId}/status")')
moderator_branch = controller[staff_start:staff_end]
moderator_only = moderator_branch.split('\n        }\n        List<Map<String,Object>> rows=', 1)[0]
assert 's.name AS subcategory' not in moderator_only
assert 'u.full_name AS owner_name' not in moderator_only
assert 'x.put("subcategory"' not in moderator_only
assert 'x.put("rank",rank)' in controller
assert 'x.put("description",f.get("description"))' in controller
assert 'x.put("date",f.get("date"))' in controller
assert 'x.put("category",f.get("category"))' in controller
assert 'Select at least 3 private secret details.' in controller
assert "data-remove-photo" in app and "new DataTransfer()" in app
assert "renderPrivatePostDetails" in app and "data-details" in app
assert "data-admin-details" in app
assert "Only the post owner or Admin" in controller
print("ROLE & PRIVACY CHECKS: PASS")
