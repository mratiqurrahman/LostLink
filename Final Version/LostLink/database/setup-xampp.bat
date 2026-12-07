@echo off
setlocal
set "XAMPP_HOME=%XAMPP_HOME%"
if "%XAMPP_HOME%"=="" set "XAMPP_HOME=C:\xampp"
if not exist "%XAMPP_HOME%\mysql\bin\mysql.exe" (
  echo Could not find XAMPP MySQL client at %XAMPP_HOME%\mysql\bin\mysql.exe
  echo Set XAMPP_HOME to your XAMPP installation folder.
  exit /b 1
)
echo Importing LostLink schema...
"%XAMPP_HOME%\mysql\bin\mysql.exe" -u root < "%~dp0schema.sql"
if errorlevel 1 goto failed
echo Applying encrypted secret-answer migration...
"%XAMPP_HOME%\mysql\bin\mysql.exe" -u root lostlink_new < "%~dp0migrations\20261205_add_encrypted_secret_answers.sql"
if errorlevel 1 goto failed
echo Creating Claim Workflow tables...
"%XAMPP_HOME%\mysql\bin\mysql.exe" -u root lostlink_new < "%~dp0migrations\20261205_claim_workflow.sql"
if errorlevel 1 goto failed
echo Importing 19 categories, 272 subcategories and 2,438 secret-detail prompts...
"%XAMPP_HOME%\mysql\bin\mysql.exe" -u root lostlink_new < "%~dp0seed-reference-data.sql"
if errorlevel 1 goto failed
echo Database setup completed. Start the Spring Boot API from the backend folder.
exit /b 0
:failed
echo Database setup failed. Check that XAMPP MySQL is running and that the root password is empty.
exit /b 1
