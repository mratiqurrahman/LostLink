# LostLink — New Local Project

LostLink is a privacy-first Lost & Found application for Bangladesh. This package is a clean rebuild using the previously approved visual direction, current requirements and the exact supplied **MIRA-Net** release.

## Current agreed scope

- Public Dashboard is an informational landing page only. **No Lost Post or Found Post feed, list, card or public detail page exists.**
- Public Dashboard and User Dashboard both provide **About** and **Privacy Policy**.
- User Dashboard sidebar contains exactly:
  - **Create Post** → Lost Post, Found Post
  - **My Post**
  - **My Matches**
  - **My Claims**
  - **Claims Received**
  - **Profile**
  - About
  - Privacy Policy
- Public account navigation has four distinct entries: **Admin Login**, **Moderator Login**, **User Login**, and **Create Account**. The Admin and Moderator forms use role-specific backend endpoints; the backend rejects the wrong role at each portal.
- Privileged accounts are never created through public registration. The optional one-time bootstrap uses environment variables (see below).
- Lost and Found posts are private. Users can view their own posts; MIRA-Net match summaries are returned only to the owner of the Lost Post.
- My Matches supports a private Claim Item workflow: Secret Detail Verification, Finder follow-up questions, claimant answers and Finder approval/rejection. No public claim feed exists; MIRA-Net ranking alone is not proof of ownership.
- Lost and Found forms use a **Location** button opening a Leaflet / OpenStreetMap picker. Users click the map or drag a marker. Raw coordinates are hidden from the UI and are never included in public summaries.
- Found posts require 3–8 photos, private contact information and at least 3 private Secret Details for every category. Lost photos are optional; both post types allow up to 8 photos. Each photo is at most 8 MB.
- The category reference set includes 19 categories, 272 subcategories and 2,438 Secret Detail templates.
- MIRA-Net is the only ranking model. Its UI/display name is exactly **MIRA-Net**. The bundled release ID is `MIRA_Net_v2_Final_Synthetic_Release_20261203`. Only no-image mode is enabled; uploaded photos are not sent to the model.
- Benchmark results in the supplied release are synthetic and must not be presented as real-world application validation.

## Local architecture

| Component | Technology | Local address |
|---|---|---|
| Public / User / Staff UI | HTML, CSS, JavaScript | `http://localhost/lostlink/` |
| Web server | XAMPP Apache | XAMPP Control Panel |
| Database | XAMPP MariaDB | `localhost:3306`, database `lostlink_new` |
| Backend API | Java 21, Spring Boot, JDBC | `http://localhost:8080/api/v1` |
| Ranking service | Python 3.11, Flask, PyTorch | `http://localhost:5000` |
| Private photo storage | Local filesystem | `uploads/private/` (outside `htdocs`) |

## Requirements

- Windows 10/11
- XAMPP with Apache and MariaDB/MySQL
- Java JDK 21
- Maven 3.9+
- Python 3.11
- VS Code
- Internet access for first dependency install, Leaflet map tiles and first `intfloat/multilingual-e5-base` model download

## First-time setup

### 1. Create a new database

Start Apache and MySQL in XAMPP. Run `database/setup-xampp.bat`. This creates a separate database named `lostlink_new` so the earlier `lostlink` database is not overwritten. It imports the approved reference data.

If XAMPP is not installed at `C:\xampp`, set `XAMPP_HOME` before running the script. If your MariaDB root account has a password, add `-p` to both `mysql.exe` commands in `database/setup-xampp.bat`.

### 2. (Optional) Bootstrap the first Admin and Moderator

The backend creates staff accounts only from explicit environment configuration; public registration always creates a regular `USER`. For this local setup, the requested Admin account can be created with the following PowerShell variables before starting the backend. Passwords may contain any non-empty value up to 128 characters; the current local demo password below is intentionally simple and is **not safe for an internet-facing deployment**.

```powershell
$env:LOSTLINK_BOOTSTRAP_ADMIN_EMAIL = "admin@gmail.com"
$env:LOSTLINK_BOOTSTRAP_ADMIN_NAME = "LostLink Administrator"
$env:LOSTLINK_BOOTSTRAP_ADMIN_PASSWORD = "admin"
.\run-backend-xampp.bat
```

Start `run-backend-xampp.bat` in that same PowerShell window. Wait until the console prints `configured the ADMIN account for admin@gmail.com`. Press **Ctrl+C** to stop the API, then clear the one-time variables and start the backend again normally. The initializer creates `admin@gmail.com` as an Admin, or updates that exact email to Admin and resets its password if the email already exists. Passwords are stored as salted PBKDF2 hashes, not plain text.

Clear the variables from the current session:

```powershell
Remove-Item Env:LOSTLINK_BOOTSTRAP_ADMIN_EMAIL,Env:LOSTLINK_BOOTSTRAP_ADMIN_NAME,Env:LOSTLINK_BOOTSTRAP_ADMIN_PASSWORD -ErrorAction SilentlyContinue
.\run-backend-xampp.bat
```

To optionally bootstrap a Moderator, use a different email and set `LOSTLINK_BOOTSTRAP_MODERATOR_EMAIL`, `LOSTLINK_BOOTSTRAP_MODERATOR_NAME`, and `LOSTLINK_BOOTSTRAP_MODERATOR_PASSWORD` in the same way. The configured account is created or updated only when those variables are present during backend startup. Keep the credentials private and replace the demo password before any shared or public deployment.

### 3. Deploy the frontend

Run `setup-frontend-xampp.bat`, then open `http://localhost/lostlink/`. If XAMPP is installed elsewhere, set `XAMPP_HOME` first.

### 4. Start the Java API

In a VS Code terminal, run:

```powershell
.\run-backend-xampp.bat
```

The API starts at `http://localhost:8080/api/v1`. The default local DB username is `root` with an empty password. If your MariaDB configuration differs, set `DB_USERNAME` / `DB_PASSWORD` in the environment before running the script.

### 5. Start MIRA-Net

In a second VS Code terminal, run:

```powershell
.\run-ml-service.bat
```

This creates `ml-service/.venv`, installs CPU PyTorch and service requirements, then starts the model service. The first prediction may download `intfloat/multilingual-e5-base`. The first prediction loads MIRA-Net and E5, so `/health` may initially report `ranking_ready: false` until a prediction is run.

### 6. Create a User account and sign in

Open `http://localhost/lostlink/`, then choose **Admin Login**, **Moderator Login**, **User Login**, or **Create Account**. Each staff portal accepts only its matching role.

## Security notes

- Public registration always creates `USER`; request fields cannot assign a privileged role.
- User, Admin and Moderator login use separate API endpoints and enforce the matching account role.
- Five failed sign-in attempts for the same email and client IP in a rolling 15-minute window trigger a temporary lockout.
- Passwords accept any non-empty value up to 128 characters and are stored using PBKDF2-HMAC-SHA256 with a per-password random salt and 210,000 iterations. Password complexity is not enforced in this local-development configuration.
- Private Found contact values are AES-GCM encrypted; Secret Detail answers are stored as keyed digests.
- Backend authorization is applied to staff routes. Moderator cannot restore removed posts or read the audit log; those actions are Admin-only.
- Staff moderation events and MIRA-Net ranking actions are recorded in `audit_events`.
- Photos are saved outside the public website directory. The photo endpoint is authenticated and owner-only (Admin may inspect for moderation); Moderator cannot access photos through this endpoint.
- Exact coordinates are required for matching but are never returned by post-list or match-summary endpoints.

The batch files contain local-development fallback secrets for convenient XAMPP use. Before any network-facing deployment, replace them with unique high-entropy secrets, enable HTTPS, configure least-privilege database access, backups, malware scanning, monitoring and production-grade rate limiting.

## MIRA-Net integration limits

The package contains the exact supplied model architecture and approved checkpoint. The checkpoint SHA-256 is verified by the ML service. The current E2 release is integrated in no-image mode and uses multilingual-E5 text similarity, optional Other-item-name similarity, event-time difference and location distance. Image availability is explicitly masked off. Photos are stored privately but are not sent to MIRA-Net. Synthetic benchmark metrics are research-benchmark results only and do not predict live-user accuracy.

## Verification

Run these checks from the project root:

```powershell
python tests/verify_package.py
node --check frontend/app.js
python -m py_compile ml-service/app.py mira_net/source/model.py
```

If Maven is installed:

```powershell
cd backend
mvn -DskipTests package
```

See `docs/REQUIREMENT_AUDIT.md`, `docs/API_CONTRACT.md`, `docs/MIRA_NET_INTEGRATION.md` and `docs/LOCAL_VERIFICATION.md`.


## Private report details and role-based access

- Post owners can open the full details and photos of their own reports.
- Admins can open full details and photos for any report.
- Moderators receive only the category name, short description and event date in the moderation list; photo and detail endpoints reject Moderator access.
- My Matches displays only each candidate’s rank, short description, Found date and category. Found Post IDs, owner identity/contact, exact location, photos and secret answers are not returned to the claimant.
- Selected post photos can be previewed and removed before a report is submitted.
- New Found-report secret answers retain their HMAC digest and also store an AES-GCM encrypted value for Owner/Admin display. Existing rows with no encrypted value remain unavailable; the old one-way digest cannot be reversed.

### Existing database migration

Before applying the migration to an existing database, create and verify a `mysqldump` backup. Then run `database/migrations/20261205_add_encrypted_secret_answers.sql` against `lostlink_new`. The `database/setup-xampp.bat` script also applies this idempotent migration after importing the schema. The Claim Workflow migration is `database/migrations/20261205_claim_workflow.sql`; it is also applied by the fresh setup script.


## Private Claim Workflow

My Matches shows each MIRA-Net Top 5 candidate using only its short description, Found date, category and rank. The Found Post ID, owner identity, exact location, photos, contact details and secret answers are not sent to the claimant in the match response.

Selecting **Claim Item** starts Secret Detail Verification. Every new Found Post requires at least three private Secret Details. The claimant must answer all 3 of 3, 3 of 4, 4 of 5, 5 of 6, or at least 85% (rounded up) for 7 or more. After success, the Finder asks 1–3 follow-up questions. The claimant answers them, then the Finder approves or rejects. Finder contact information is released to the claimant only after approval.

The claimant manages their submissions and timestamped claim history in **My Claims**. The Finder manages incoming requests in **Claims Received**. These are authenticated private workflows, not public claim pages. Apply `database/migrations/20261205_claim_workflow.sql` after the base schema and encrypted-secret migration; `database/setup-xampp.bat` applies both migrations for a fresh local setup.
