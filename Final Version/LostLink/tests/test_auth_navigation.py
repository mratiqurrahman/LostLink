from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
controller = (ROOT / "backend/src/main/java/com/lostlink/controller/LostLinkApiController.java").read_text(encoding="utf-8")
initializer = (ROOT / "backend/src/main/java/com/lostlink/config/BootstrapStaffInitializer.java").read_text(encoding="utf-8")
app = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")

assert 'data-auth="admin">Admin Login' in html
assert 'data-auth="moderator">Moderator Login' in html
assert 'data-auth="login">User Login' in html
assert 'data-auth="register">Create Account' in html
assert 'data-auth="staff"' not in html
assert "'/auth/admin-login'" in app and "'/auth/moderator-login'" in app
assert '@PostMapping("/auth/admin-login")' in controller
assert '@PostMapping("/auth/moderator-login")' in controller
assert '@PostMapping("/auth/staff-login")' not in controller
assert 'requiredRole.equals(foundRole)' in controller
assert 'STAFF' not in controller[controller.index('@PostMapping("/auth/login")'):controller.index('@PostMapping("/auth/logout")')]
assert 'password.isEmpty()||password.length()>128' in controller
assert 'strongPassword' not in controller
assert 'password.length()>128' in initializer
assert 'UPDATE users SET full_name=?,password_hash=?,account_role=?' in initializer
assert 'LOSTLINK_BOOTSTRAP_ADMIN_EMAIL' in initializer
print("AUTH NAVIGATION & PASSWORD POLICY CHECKS: PASS")
