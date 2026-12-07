# LostLink — Scope and Architecture

## Product scope

LostLink is a private Lost & Found reporting and candidate-discovery application. Public pages explain the service but do not expose reports.

## Canonical navigation

- Public Dashboard: Home / About / Privacy Policy / User Login / Create Account / Admin-Moderator Login. It has no Lost or Found feed.
- User Dashboard: Create Post (Lost Post, Found Post), My Post, My Matches, Profile, About, Privacy Policy.
- Staff Dashboard: Dashboard, Manage Posts, About, Privacy Policy. Admin additionally receives Audit Log. Staff permissions are enforced in the backend.

## Workflows

1. A registered user creates a Lost Post or Found Post.
2. The user chooses an event location through an interactive Leaflet/OpenStreetMap picker. No manual coordinate entry is provided.
3. Users can see only their own posts in My Post.
4. A user selects one of their own Lost Posts and runs MIRA-Net. The backend filters eligible Found candidates and returns up to five ranked summaries to that user.
5. Private Claim Item workflow begins with Secret Detail Verification, then Finder follow-up questions and a Finder decision. Contact is released only after approval. MIRA-Net ranking alone is not proof of ownership.

## Privacy boundaries

- No public endpoint returns posts.
- No Lost or Found report appears on the Public Dashboard.
- `/posts/mine` is scoped to the authenticated owner.
- `/posts/{id}/suggestions` requires the Lost Post to belong to the authenticated user.
- Match summaries do not include coordinates, contact values, photos, owner IDs or Secret Detail answers.
- Exact coordinates are stored only for model feature generation and are not exposed through post summaries.
- Photos are stored outside Apache `htdocs`; authenticated photo retrieval is owner-only, with Admin moderation access.

## Roles

- `USER`: create posts, view own posts, run MIRA-Net for own Lost Posts, view profile and information pages.
- `MODERATOR`: staff dashboard with only category name, short description and event date in the moderation list; may remove/close reports. Cannot retrieve full post details or photos, restore removed reports, access the Admin audit log or create privileged accounts.
- `ADMIN`: all Moderator capabilities plus full details and photos for all posts, restore removed posts and review audit events.

Staff accounts are created only through explicit environment-variable bootstrap. Public registration always assigns `USER`. Admin and Moderator have separate role-specific login endpoints. Passwords accept any non-empty value up to 128 characters in this local-development configuration and are stored as salted PBKDF2 hashes.

## Local architecture

```text
Browser
  └── XAMPP Apache: http://localhost/lostlink/
        └── HTML/CSS/JavaScript + Leaflet map picker
              └── Spring Boot API: http://localhost:8080/api/v1
                    ├── MariaDB database: lostlink_new
                    ├── private photo storage: uploads/private/
                    └── Python MIRA-Net service: http://localhost:5000
                          ├── supplied checkpoint + architecture
                          └── multilingual-E5 encoder
```

The browser never calls the Python model service directly. Model scores remain server-side; the UI receives candidate order only.
