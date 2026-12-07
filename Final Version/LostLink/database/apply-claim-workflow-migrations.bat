@echo off
setlocal
set "XAMPP_HOME=%XAMPP_HOME%"
if "%XAMPP_HOME%"=="" set "XAMPP_HOME=C:\xampp"
if not exist "%XAMPP_HOME%\mysql\bin\mysql.exe" (
  echo Could not find XAMPP MySQL client at %XAMPP_HOME%\mysql\bin\mysql.exe
  exit /b 1
)
echo Applying encrypted secret-answer migration...
"%XAMPP_HOME%\mysql\bin\mysql.exe" -u root lostlink_new < "%~dp0migrations\20261205_add_encrypted_secret_answers.sql"
if errorlevel 1 goto failed
echo Applying Claim Workflow migration...
"%XAMPP_HOME%\mysql\bin\mysql.exe" -u root lostlink_new < "%~dp0migrations\20261205_claim_workflow.sql"
if errorlevel 1 goto failed
echo LostLink claim migrations applied successfully.
exit /b 0
:failed
echo Migration failed. Check XAMPP MySQL status and database backup.
exit /b 1
