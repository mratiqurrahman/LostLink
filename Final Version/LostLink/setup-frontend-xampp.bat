@echo off
setlocal
set "XAMPP_HOME=%XAMPP_HOME%"
if "%XAMPP_HOME%"=="" set "XAMPP_HOME=C:\xampp"
if not exist "%XAMPP_HOME%\htdocs" (echo Could not find XAMPP htdocs at %XAMPP_HOME%\htdocs & exit /b 1)
if not exist "%XAMPP_HOME%\htdocs\lostlink" mkdir "%XAMPP_HOME%\htdocs\lostlink"
robocopy "%~dp0frontend" "%XAMPP_HOME%\htdocs\lostlink" /E /NFL /NDL /NJH /NJS /NP
if errorlevel 8 exit /b 1
echo Frontend deployed to %XAMPP_HOME%\htdocs\lostlink
echo Open http://localhost/lostlink/
