# LostLink Requirement Audit — Final Review

Review date: 2026-12-05

The current user's latest decisions are treated as authoritative over any earlier, conflicting scope. The review was performed twice: first by the automated package checks and syntax checks, then by a separate manual source/structure review against the canonical requirement list.

## Requirement-by-requirement result

| Requirement | Result | Implementation evidence |
|---|---|---|
| No Lost Posts or Found Posts visible on Public Dashboard | PASS (static) | Public landing page is informational only; no post feed or public post-list endpoint exists. |
| About and Privacy Policy on Public Dashboard | PASS (static) | Public landing-page content and footer links route to both pages; these are not in the account navigation row. |
| About and Privacy Policy on User Dashboard | PASS (static) | Both are in the User Dashboard information navigation. |
| Separate Admin / Moderator Login options | PASS (static) | Public account navigation has separate Admin Login and Moderator Login entries. Frontend calls `/auth/admin-login` and `/auth/moderator-login`; backend enforces the exact role. |
| Public registration cannot create staff | PASS (static) | Registration insert hard-codes `account_role='USER'`; staff bootstrap is environment-only. |
| Password complexity policy removed | PASS (static) | Registration and bootstrap accept any non-empty password up to 128 characters; PBKDF2 hashing remains enabled. |
| Admin and Moderator have different permissions | PASS (static) | Moderator can see only category, short description and event date, and can remove/close; Admin can view full details/photos, restore and view audit events. Backend checks roles on each protected endpoint. |
| User sidebar has Create Post with Lost/Found sub-options | PASS (static) | `Create Post` expands `Lost Post` and `Found Post`. |
| User sidebar has My Post, My Matches and Profile | PASS (static) | Exact labels and routes present. |
| Home and Explore Found Items removed from user sidebar | PASS (static) | Neither route nor label is in the sidebar. |
| No default credentials embedded in client code | PASS (static) | The requested local Admin credential is documented for one-time environment bootstrap only; it is not embedded in frontend source. |
| Location button opens interactive map | PASS (static) | Leaflet map uses OpenStreetMap tiles; click or drag marker to choose location. |
| No manual latitude/longitude inputs | PASS (static) | Coordinates are hidden form values; no visible coordinate text/number fields. Backend requires both selected values. |
| Exact coordinates stay private | PASS (static) | My Post, staff summaries and MIRA-Net responses omit coordinates. |
| Private Claim Item workflow | IMPLEMENTED (static) | Claim tables and authenticated APIs support secret verification, Finder questions, claimant answers, Finder decision and post-approval contact release. No public claim feed exists. |
| Matching is through My Matches and MIRA-Net | PASS (static) | Authenticated Lost-Post owner invokes MIRA-Net and receives at most five candidates. |
| MIRA-Net only; display name exactly MIRA-Net | PASS (static) | Exact approved release checkpoint and source architecture bundled; no alternate model integrated. |
| No DC-Precheck | PASS (static) | No DC-Precheck service, adapter, route or model integration. |
| Synthetic benchmark not represented as real-world validation | PASS (static) | README, About page and model integration notes clearly qualify synthetic results. |
| Owner/Admin full details and photo access; Moderator-limited view | PASS (static) | Owner sees own details/photos; Admin sees all; Moderator API returns only category, short description, event date and an opaque action ID. Moderator photo/detail endpoints are denied. |
| Encrypted Found secret answers | PASS (static) | New answers retain HMAC digest and add AES-GCM encrypted copy; legacy digest-only answers remain unrecoverable. |
| My Matches privacy | PASS (static) | Browser receives only rank, short description, Found date and category; no Found Post ID, owner identity/contact, location, photos or secret answers. |
| Photo selection preview | PASS (static) | User can preview selected local images and remove a chosen file before post submission. |
| Preserve local XAMPP / VS Code workflow | PASS (static) | Setup scripts, Java 21 Spring API, MariaDB schema, Python ML runner and workspace included. |

## Two review passes

### Pass 1 — Automated checks

- `python tests/verify_package.py`: PASS.
- `python tests/test_role_privacy.py`: PASS.
- `python tests/test_auth_navigation.py`: PASS.
- Claim workflow static checks: PASS (migration, API routes, UI navigation, candidate privacy and three-detail minimum).
- `node --check frontend/app.js`: PASS.
- `python -m py_compile ml-service/app.py mira_net/source/model.py`: PASS.
- MIRA-Net checkpoint SHA-256 compared with the official release manifest: PASS.
- Category data counts: 19 categories, 272 subcategories, 2,438 Secret Detail templates: PASS.

### Pass 2 — Independent manual review

- Re-read public/user/staff navigation and information-page routes: PASS.
- Re-read the Owner/Admin details endpoints, photo authorization, Moderator field-limited query, and rank-only match response: PASS.
- Re-read auth controller, registration role assignment, separate Admin/Moderator login endpoints, exact role checks, relaxed password validation and bootstrap initializer: PASS.
- Re-read post creation, hidden map coordinate handling, owner-scoped post list and owner-scoped MIRA-Net suggestions: PASS.
- Re-read claim migration and API authorization: claimant/finder access is scoped to their own claims; secret answers and follow-up answers are encrypted at rest.
- Re-read ML service to confirm approved checkpoint digest and explicit no-image mode: PASS.
- Re-read docs and startup scripts for database name consistency (`lostlink_new`): PASS.

## Not verified in this build environment

- Maven is not installed in the build container, so `mvn -DskipTests package` could not be executed here. The modified Spring controller requires a full Maven compile on the Windows/XAMPP machine.
- XAMPP / MariaDB is not available here, so schema import and live SQL/API integration were not run.
- Browser-driven UI testing, actual Leaflet tile loading, file upload, live MIRA-Net inference and first-time multilingual-E5 download require the user's Windows machine and internet access.

Therefore this is a statically reviewed local-development package, not a production-certified build. The user should run the documented runtime checklist after extracting the ZIP.
