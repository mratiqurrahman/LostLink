# Local Verification Checklist

The package has been checked statically for its agreed scope. Runtime checks that require Windows/XAMPP or external network access must be performed on the user's machine.

## Static checks

- [ ] `python tests/verify_package.py`
- [ ] `python tests/test_role_privacy.py`
- [ ] `node --check frontend/app.js`
- [ ] `python -m py_compile ml-service/app.py mira_net/source/model.py`
- [ ] `cd backend; mvn -DskipTests package`
- [ ] Confirm the checkpoint SHA-256 against `mira_net/release_manifest.json`.

## Runtime checks after setup

- [ ] Before database changes, take and verify a `mysqldump` backup.
- [ ] Apply `database/migrations/20261205_add_encrypted_secret_answers.sql` and `database/migrations/20261205_claim_workflow.sql` to an existing `lostlink_new` database (or run `database/setup-xampp.bat`, which applies both migrations for a fresh setup).
- [ ] Start API and verify `/api/v1/health`.
- [ ] Start MIRA-Net; run one prediction and verify `ranking_ready=true` after model loading.
- [ ] Register a USER; confirm it cannot use the staff-login endpoint.
- [ ] Bootstrap `admin@gmail.com` with the configured local password `admin` via environment variables; verify Admin Login succeeds.
- [ ] Verify the Admin account is rejected by Moderator Login and User Login.
- [ ] Verify a Moderator account is rejected by Admin Login and User Login.
- [ ] Register a USER with a simple password (for example, `x`); confirm the password complexity rule is no longer enforced.
- [ ] Verify empty passwords are rejected and password values longer than 128 characters are rejected.
- [ ] Confirm a Moderator receives 403 on `/api/v1/admin/audit` and cannot restore a removed post.
- [ ] Confirm an Admin can restore a post and view audit events.
- [ ] Create a Lost Post and a Found Post; map marker click and drag must set location without visible coordinate text inputs.
- [ ] Confirm My Post returns only the signed-in user's posts and the owner can view their own details/photos.
- [ ] Confirm another USER cannot open a different user's detail endpoint or photo endpoint.
- [ ] Confirm Admin can open any post's details/photos; Moderator is denied both.
- [ ] Confirm Moderator API/UI exposes only category, short description and event date (the opaque ID is for moderation actions only).
- [ ] Run My Matches and verify each result exposes only rank, short description, Found date and category; no Found Post ID, owner identity/contact, exact location, photos, secret answers or model scores are returned.
- [ ] Create a Found Post with at least three Secret Details; verify fewer than three are rejected for every category.
- [ ] Verify Claim Item resolves the selected Top 5 candidate by Lost Post ID + rank and starts Secret Detail Verification.
- [ ] Verify the answer threshold for 3, 4, 5, 6 and 7+ secret details.
- [ ] Verify successful verification enables Finder 1–3 questions, claimant answers, Finder review and approve/reject.
- [ ] Confirm Finder contact is absent from My Claims before approval and appears only after approval.
- [ ] Confirm claimant cannot read another user’s claims and Finder cannot read claims for another Finder’s Found Posts.
- [ ] Create a new Found Post and verify the secret answer digest and encrypted copy are both stored; verify the owner/Admin can view the answer. Existing legacy digests alone cannot be reversed.
- [ ] Confirm the Public Dashboard has no Lost or Found posts or public post-list API.
- [ ] Confirm photos are stored under `uploads/private`, not in Apache `htdocs`.

## Verification boundary

This is a local development build. Static verification does not equal live integration or production security certification. Map tiles, dependency downloads, MariaDB, the first E5 model download and live MIRA-Net inference require a working local environment and network access.
