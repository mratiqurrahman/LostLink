@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "DB_URL=jdbc:mariadb://localhost:3306/lostlink_new?useUnicode=true&characterEncoding=utf8"
set "DB_USERNAME=root"
if not defined DB_PASSWORD set "DB_PASSWORD="
if not defined JWT_SECRET set "JWT_SECRET=local-development-jwt-secret-change-before-deployment-2026"
if not defined ENCRYPTION_SECRET set "ENCRYPTION_SECRET=local-development-encryption-secret-change-before-deployment"
set "ML_URL=http://127.0.0.1:5000"
if not defined ML_SHARED_TOKEN set "ML_SHARED_TOKEN=local-development-ml-token"
set "STORAGE_ROOT=%PROJECT_ROOT%uploads\private"
set "ALLOWED_ORIGINS=http://localhost,http://localhost:80,http://127.0.0.1"
where java >nul 2>nul || (echo Java JDK 21 is required. & exit /b 1)
where mvn >nul 2>nul || (echo Maven 3.9 or newer is required. & exit /b 1)
cd /d "%PROJECT_ROOT%backend"
echo Starting LostLink API at http://localhost:8080/api/v1
mvn spring-boot:run
