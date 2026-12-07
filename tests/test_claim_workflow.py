from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
controller = (ROOT / 'backend/src/main/java/com/lostlink/controller/LostLinkApiController.java').read_text(encoding='utf-8')
frontend = (ROOT / 'frontend/app.js').read_text(encoding='utf-8')
html = (ROOT / 'frontend/index.html').read_text(encoding='utf-8')
migration = (ROOT / 'database/migrations/20261205_claim_workflow.sql').read_text(encoding='utf-8')

# Required-answer policy agreed for Secret Detail Verification.
def required(total):
    if total == 3: return 3
    if total == 4: return 3
    if total == 5: return 4
    if total == 6: return 5
    return __import__('math').ceil(total * .85)

assert [required(n) for n in range(3, 10)] == [3, 3, 4, 5, 6, 7, 8]
assert 'if(total==3) return 3; if(total==4) return 3; if(total==5) return 4; if(total==6) return 5;' in controller
assert '(int)Math.ceil(total*0.85d)' in controller
assert 'Select at least 3 private secret details.' in controller
assert 'const min=3' in frontend

# The match response includes only the allowed claimant-facing summary.
for field in ['x.put("rank",rank)', 'x.put("description",f.get("description"))', 'x.put("date",f.get("date"))', 'x.put("category",f.get("category"))']:
    assert field in controller
assert 'data-claim-rank' in frontend and 'Claim Item' in frontend
assert 'data-route="my-claims"' in html and 'data-route="claims-received"' in html

# Backend state machine and party-scoped access routes.
for route in [
    '@PostMapping("/claims")', '@PostMapping("/claims/{claimId}/verify")',
    '@GetMapping("/claims/mine")', '@GetMapping("/claims/received")',
    '@PostMapping("/claims/{claimId}/questions")', '@PostMapping("/claims/{claimId}/answers")',
    '@PostMapping("/claims/{claimId}/decision")'
]:
    assert route in controller, route
for status in ['VERIFICATION_PENDING', 'VERIFICATION_FAILED', 'QUESTIONS_PENDING', 'CLAIMANT_ANSWERS_PENDING', 'REVIEW_PENDING', 'APPROVED', 'REJECTED']:
    assert status in controller and status in frontend, status
assert 'security.encrypt(answer)' in controller
assert "if(!\"ACTIVE\".equals(String.valueOf(found.get(\"post_status\"))))" in controller
assert "Another claim was approved for this Found Post." in controller
assert 'CREATE TABLE IF NOT EXISTS claims' in migration
assert 'CREATE TABLE IF NOT EXISTS claim_questions' in migration
assert 'CREATE TABLE IF NOT EXISTS claim_question_answers' in migration
assert 'CREATE TABLE IF NOT EXISTS claim_status_history' in migration
assert 'recordClaimStatus' in controller and 'history' in controller
print('CLAIM WORKFLOW STATIC CHECKS: PASS')
